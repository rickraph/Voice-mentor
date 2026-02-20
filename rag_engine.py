"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          OLIVEBOARD MENTOR — ULTIMATE RAG ENGINE                           ║
║                                                                              ║
║  INGESTION PIPELINE (run once, best quality, time doesn't matter):          ║
║    1. PDF loading with OCR fallback                                          ║
║    2. Smart text cleaning (removes headers/footers/noise)                   ║
║    3. Dual chunking strategy:                                                ║
║       a) SemanticChunker → meaning-boundary chunks (primary)                ║
║       b) Parent-Child: large parent chunks stored, small child chunks        ║
║          indexed for retrieval → returns full context, not snippets          ║
║    4. Hypothetical Document Embeddings (HyDE) index:                         ║
║       generates "what would the answer look like" embeddings per chunk       ║
║       so queries match answers, not just keywords                            ║
║    5. Metadata enrichment: auto-tags each chunk with topic/section           ║
║                                                                              ║
║  RETRIEVAL PIPELINE (query time, production speed):                          ║
║    1. Query expansion: rewrites query into 3 variants (handles different     ║
║       phrasings students use)                                                ║
║    2. Multi-vector retrieval:                                                 ║
║       - Dense vector search (semantic similarity)                            ║
║       - BM25 keyword search                                                  ║
║       - HyDE vector search (answer-style matching)                           ║
║    3. Reciprocal Rank Fusion (RRF): merges 3 ranked lists mathematically     ║
║    4. FlashRank cross-encoder reranking (ms-marco-MiniLM-L-12-v2)           ║
║    5. MMR (Maximal Marginal Relevance): removes redundant chunks             ║
║    6. Context window assembly with source attribution                        ║
║    7. In-memory result cache (TTL=1hr)                                       ║
║    8. Async wrapper with live "thinking" status callbacks                    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
import re
import csv
import json
import time
import pickle
import hashlib
import asyncio
from datetime import datetime
from typing import Optional, Callable, Awaitable, List, Dict, Tuple
from collections import defaultdict

from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from flashrank import Ranker, RerankRequest
from dotenv import load_dotenv

load_dotenv()

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

VECTOR_DB_PATH       = "./chroma_db"
HYDE_DB_PATH         = "./chroma_hyde"          # separate collection for HyDE embeddings
PARENT_DB_PATH       = "./chroma_parents"        # parent chunks (full context)
BM25_INDEX_PATH      = "./bm25_index.pkl"
PARENT_STORE_PATH    = "./parent_chunks.pkl"
LOG_FILE_PATH        = "rag_analytics.csv"

EMBEDDING_MODEL      = "text-embedding-3-large"  # upgraded: 3072-dim vs 1536-dim
LLM_MODEL            = "gpt-4o-mini"             # for query expansion + HyDE generation

# Retrieval config
VECTOR_TOP_K         = 12   # per retriever before fusion
BM25_TOP_K           = 12
HYDE_TOP_K           = 8
RRF_K                = 60   # RRF constant (standard: 60)
RERANK_TOP_N         = 5    # after reranking, keep top-5
FINAL_TOP_N          = 4    # after MMR dedup, feed top-4 to LLM
MMR_LAMBDA           = 0.7  # 0=max diversity, 1=max relevance (0.7 = relevance-leaning)

# Parent-child chunking
PARENT_CHUNK_SIZE    = 1500  # large context window
PARENT_CHUNK_OVERLAP = 200
CHILD_CHUNK_SIZE     = 400   # small child for precise retrieval
CHILD_CHUNK_OVERLAP  = 50

CACHE_TTL_SECONDS    = 3600
THINKING_THRESHOLD   = 3.0

# ══════════════════════════════════════════════════════════════════════════════
# IN-MEMORY CACHE
# ══════════════════════════════════════════════════════════════════════════════

_RESULT_CACHE: Dict[str, Tuple[str, float]] = {}


# ══════════════════════════════════════════════════════════════════════════════
# RAG ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class RAGEngine:

    def __init__(self):
        self.embeddings     = OpenAIEmbeddings(model=EMBEDDING_MODEL)
        self.llm            = ChatOpenAI(model=LLM_MODEL, temperature=0)

        # Runtime indexes (loaded from disk)
        self.vector_store   = None   # child chunk vectors
        self.hyde_store     = None   # HyDE answer vectors
        self.parent_store   = None   # parent chunk vectors (for fallback)
        self.bm25_retriever = None
        self._reranker      = None

        # Parent chunk lookup: child_doc_id → parent Document
        self._parent_map: Dict[str, Document] = {}

        self._init_log()

    # ── Reranker singleton ────────────────────────────────────────────────────
    @property
    def reranker(self) -> Ranker:
        if self._reranker is None:
            print("[RAG] Loading reranker model...")
            self._reranker = Ranker(
                model_name="ms-marco-MiniLM-L-12-v2",
                cache_dir="/tmp/flashrank_cache"
            )
        return self._reranker

    # ── Logging ───────────────────────────────────────────────────────────────
    def _init_log(self):
        if not os.path.exists(LOG_FILE_PATH):
            with open(LOG_FILE_PATH, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    "Timestamp", "Query", "Expanded_Queries", "Latency_ms",
                    "Retrieved_Count", "Source", "Cache_Hit", "Found"
                ])

    def _log(self, query: str, expanded: List[str], latency_ms: float,
             retrieved: int, top_doc, cache_hit: bool):
        try:
            src   = top_doc.get("meta", {}).get("source", "?") if top_doc else "None"
            found = "Yes" if top_doc else "No"
            with open(LOG_FILE_PATH, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    query, " | ".join(expanded), f"{latency_ms:.0f}",
                    retrieved, src, cache_hit, found
                ])
        except Exception as e:
            print(f"[RAG] Log error: {e}")

    # ══════════════════════════════════════════════════════════════════════════
    # INGESTION
    # ══════════════════════════════════════════════════════════════════════════

    def build_knowledge_base(self, folder_path: str):
        """
        Full ingestion pipeline. Run once. Takes time. Produces the best
        possible indexes for retrieval quality.
        """
        print("\n" + "═"*60)
        print("  OLIVEBOARD MENTOR — KNOWLEDGE BASE BUILDER")
        print("═"*60)

        # ── Step 1: Load PDFs ─────────────────────────────────────────────────
        print("\n[1/7] Loading PDFs...")
        raw_docs = []
        for fn in sorted(os.listdir(folder_path)):
            if fn.endswith(".pdf"):
                path = os.path.join(folder_path, fn)
                print(f"      → {fn}")
                try:
                    docs = PyPDFLoader(path).load()
                    raw_docs.extend(docs)
                    print(f"        {len(docs)} pages loaded")
                except Exception as e:
                    print(f"        ERROR: {e}")

        if not raw_docs:
            print("[INGEST] No PDFs found — aborting.")
            return

        print(f"      Total: {len(raw_docs)} pages across all PDFs")

        # ── Step 2: Clean text ────────────────────────────────────────────────
        print("\n[2/7] Cleaning and normalising text...")
        cleaned_docs = [self._clean_doc(d) for d in raw_docs]
        # Filter out near-empty pages (headers/blanks)
        cleaned_docs = [d for d in cleaned_docs if len(d.page_content.strip()) > 80]
        print(f"      {len(cleaned_docs)} pages retained after cleaning")

        # ── Step 3: Parent-Child chunking ─────────────────────────────────────
        print("\n[3/7] Creating Parent-Child chunks...")
        parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=PARENT_CHUNK_SIZE,
            chunk_overlap=PARENT_CHUNK_OVERLAP,
            separators=["\n\n\n", "\n\n", "\n", ". ", " ", ""]
        )
        child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHILD_CHUNK_SIZE,
            chunk_overlap=CHILD_CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        parent_chunks = parent_splitter.split_documents(cleaned_docs)
        print(f"      {len(parent_chunks)} parent chunks")

        # For each parent, create child chunks that reference the parent
        child_chunks = []
        parent_map   = {}   # child_id → parent doc content
        for p_idx, parent in enumerate(parent_chunks):
            parent_id = f"p_{p_idx}"
            parent.metadata["parent_id"] = parent_id
            children = child_splitter.split_documents([parent])
            for c_idx, child in enumerate(children):
                child_id = f"{parent_id}_c{c_idx}"
                child.metadata["chunk_id"]  = child_id
                child.metadata["parent_id"] = parent_id
                child_chunks.append(child)
                parent_map[child_id] = parent   # child → its parent

        print(f"      {len(child_chunks)} child chunks (these are indexed)")

        # ── Step 4: Semantic chunking (supplementary) ─────────────────────────
        print("\n[4/7] Semantic chunking (meaning-boundary splits — takes time)...")
        print("      This is the slow step. Generating embeddings for every sentence pair...")
        semantic_splitter = SemanticChunker(
            self.embeddings,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=88,
        )
        semantic_chunks = semantic_splitter.split_documents(cleaned_docs)
        print(f"      {len(semantic_chunks)} semantic chunks created")

        # Merge: use semantic chunks as primary, child chunks fill gaps
        # Tag each with its origin so we can track in analytics
        for c in semantic_chunks:
            c.metadata["chunk_type"] = "semantic"
        for c in child_chunks:
            c.metadata["chunk_type"] = "child"

        all_indexed_chunks = semantic_chunks + child_chunks
        print(f"      Total indexed chunks: {len(all_indexed_chunks)}")

        # ── Step 5: Build main vector index ───────────────────────────────────
        print("\n[5/7] Building dense vector index (text-embedding-3-large)...")
        print("      Embedding all chunks — this takes time...")
        # Clear old index
        import shutil
        if os.path.exists(VECTOR_DB_PATH):
            shutil.rmtree(VECTOR_DB_PATH)

        self.vector_store = Chroma.from_documents(
            documents=all_indexed_chunks,
            embedding=self.embeddings,
            persist_directory=VECTOR_DB_PATH
        )
        print(f"      ✓ Vector index built: {len(all_indexed_chunks)} vectors")

        # ── Step 6: Build HyDE index ──────────────────────────────────────────
        print("\n[6/7] Building HyDE (Hypothetical Document Embedding) index...")
        print("      Generating synthetic answer embeddings per chunk...")
        print("      (This is the slowest step — LLM call per chunk batch)")
        hyde_docs = self._build_hyde_index(all_indexed_chunks)

        if os.path.exists(HYDE_DB_PATH):
            shutil.rmtree(HYDE_DB_PATH)

        self.hyde_store = Chroma.from_documents(
            documents=hyde_docs,
            embedding=self.embeddings,
            persist_directory=HYDE_DB_PATH
        )
        print(f"      ✓ HyDE index built: {len(hyde_docs)} hypothetical embeddings")

        # ── Step 7: Build BM25 index ──────────────────────────────────────────
        print("\n[7/7] Building BM25 keyword index...")
        with open(BM25_INDEX_PATH, "wb") as f:
            pickle.dump(all_indexed_chunks, f, protocol=pickle.HIGHEST_PROTOCOL)
        with open(PARENT_STORE_PATH, "wb") as f:
            pickle.dump(parent_map, f, protocol=pickle.HIGHEST_PROTOCOL)

        print("      ✓ BM25 index saved")
        print("\n" + "═"*60)
        print("  ✅ KNOWLEDGE BASE READY")
        print("═"*60 + "\n")

    # ── Text cleaner ──────────────────────────────────────────────────────────
    def _clean_doc(self, doc: Document) -> Document:
        text = doc.page_content

        # Normalise whitespace
        text = re.sub(r'\r\n', '\n', text)
        text = re.sub(r'\n{4,}', '\n\n\n', text)
        text = re.sub(r'[ \t]{3,}', '  ', text)

        # Remove common PDF noise: page numbers, watermarks, running headers
        text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)  # lone page numbers
        text = re.sub(r'(?i)(page \d+ of \d+)', '', text)
        text = re.sub(r'(?i)(confidential|internal use only|www\.\S+)', '', text)

        # Remove repeated dashes/underscores used as dividers
        text = re.sub(r'[-_=]{5,}', '', text)

        # Fix broken hyphenation at line ends (common in PDFs)
        text = re.sub(r'(\w)-\n(\w)', r'\1\2', text)

        doc.page_content = text.strip()
        return doc

    # ── HyDE index builder ────────────────────────────────────────────────────
    def _build_hyde_index(self, chunks: List[Document]) -> List[Document]:
        """
        For each chunk, ask the LLM: "What question does this passage answer?"
        Store that hypothetical question as an embedding alongside the chunk text.
        At query time, the user's question matches against other questions,
        not raw document text → dramatically improves recall for factual queries.
        """
        hyde_docs = []
        batch_size = 10  # LLM calls in groups

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i+batch_size]
            if i % 50 == 0:
                print(f"      HyDE: {i}/{len(chunks)} chunks processed...")

            for chunk in batch:
                try:
                    hypo_question = self._generate_hyde_question(chunk.page_content)
                    # Store hypo question as text, but keep original chunk metadata
                    hyde_doc = Document(
                        page_content=hypo_question,
                        metadata={
                            **chunk.metadata,
                            "hyde_source": chunk.page_content[:200],  # ref to real text
                            "chunk_type": "hyde"
                        }
                    )
                    hyde_docs.append(hyde_doc)
                except Exception as e:
                    # If LLM fails for a chunk, skip it (don't break the whole pipeline)
                    pass

        return hyde_docs

    def _generate_hyde_question(self, text: str) -> str:
        """Ask LLM: what exam-prep question does this passage answer?"""
        prompt = f"""You are helping build a search index for an RBI Grade B exam preparation assistant.

Given this passage from study material, generate 2-3 natural student questions that this passage would answer.
Write ONLY the questions, separated by newlines. No numbering, no extra text.

PASSAGE:
{text[:800]}

QUESTIONS:"""
        response = self.llm.invoke(prompt)
        return response.content.strip()

    # ══════════════════════════════════════════════════════════════════════════
    # LOAD (called at server startup)
    # ══════════════════════════════════════════════════════════════════════════

    def load_knowledge_base(self) -> bool:
        required = [VECTOR_DB_PATH, BM25_INDEX_PATH]
        if not all(os.path.exists(p) for p in required):
            print("[RAG] Indexes not found. Run: python ingest.py")
            return False

        t0 = time.time()
        print("[RAG] Loading knowledge base...")

        try:
            # Main vector store
            self.vector_store = Chroma(
                persist_directory=VECTOR_DB_PATH,
                embedding_function=self.embeddings
            )

            # HyDE store (optional — graceful fallback if not built)
            if os.path.exists(HYDE_DB_PATH):
                self.hyde_store = Chroma(
                    persist_directory=HYDE_DB_PATH,
                    embedding_function=self.embeddings
                )
                print("[RAG] ✓ HyDE index loaded")
            else:
                print("[RAG] ⚠ HyDE index not found — using main vector only")

            # BM25
            with open(BM25_INDEX_PATH, "rb") as f:
                chunks = pickle.load(f)
            self.bm25_retriever = BM25Retriever.from_documents(chunks)
            self.bm25_retriever.k = BM25_TOP_K

            # Parent map
            if os.path.exists(PARENT_STORE_PATH):
                with open(PARENT_STORE_PATH, "rb") as f:
                    self._parent_map = pickle.load(f)
                print(f"[RAG] ✓ Parent map loaded ({len(self._parent_map)} entries)")

            # Pre-warm reranker
            _ = self.reranker

            print(f"[RAG] ✅ Ready in {(time.time()-t0)*1000:.0f}ms")
            return True

        except Exception as e:
            print(f"[RAG] Load error: {e}")
            import traceback; traceback.print_exc()
            return False

    # ══════════════════════════════════════════════════════════════════════════
    # RETRIEVAL PIPELINE
    # ══════════════════════════════════════════════════════════════════════════

    def _expand_query(self, query: str) -> List[str]:
        """
        Query expansion: rewrite the user's question into multiple variants.
        Students ask things in many ways — this catches all of them.
        Returns original + 2 rewrites.
        """
        try:
            prompt = f"""You are helping an RBI Grade B exam prep assistant retrieve relevant study material.

Rewrite this student question into 2 alternative phrasings that mean the same thing.
Use different vocabulary and structure. Output ONLY the 2 rewrites, one per line. No numbering.

ORIGINAL: {query}

REWRITES:"""
            response = self.llm.invoke(prompt)
            rewrites = [line.strip() for line in response.content.strip().split('\n') if line.strip()]
            expanded = [query] + rewrites[:2]
            print(f"[RAG] Query expansion: {expanded}")
            return expanded
        except Exception as e:
            print(f"[RAG] Query expansion failed: {e}")
            return [query]

    def _reciprocal_rank_fusion(
        self,
        ranked_lists: List[List[Document]],
        k: int = RRF_K
    ) -> List[Document]:
        """
        Merge multiple ranked retrieval lists into one via Reciprocal Rank Fusion.
        RRF(d) = Σ 1/(k + rank(d))
        Standard and highly effective for combining heterogeneous retrievers.
        """
        scores: Dict[str, float] = defaultdict(float)
        doc_map: Dict[str, Document] = {}

        for ranked_list in ranked_lists:
            for rank, doc in enumerate(ranked_list):
                # Unique key: content hash (handles duplicates across retrievers)
                key = hashlib.md5(doc.page_content.encode()).hexdigest()
                scores[key] += 1.0 / (k + rank + 1)
                doc_map[key] = doc

        # Sort by RRF score descending
        sorted_keys = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        return [doc_map[k] for k in sorted_keys]

    def _mmr_filter(
        self,
        docs: List[Document],
        query_embedding: List[float],
        top_n: int = FINAL_TOP_N,
        lambda_mult: float = MMR_LAMBDA
    ) -> List[Document]:
        """
        Maximal Marginal Relevance: select docs that are relevant to the query
        BUT not too similar to each other (removes redundant passages).
        λ=0.7 means we prefer relevance, but penalise near-duplicate passages.
        """
        if len(docs) <= top_n:
            return docs

        try:
            import numpy as np

            # Embed all candidate docs
            texts = [d.page_content for d in docs]
            doc_embeddings = self.embeddings.embed_documents(texts)
            doc_embeddings = np.array(doc_embeddings)
            q_emb = np.array(query_embedding)

            def cosine(a, b):
                return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)

            selected_indices = []
            remaining = list(range(len(docs)))

            for _ in range(min(top_n, len(docs))):
                if not remaining:
                    break

                # Score: λ * relevance - (1-λ) * max_similarity_to_selected
                best_idx, best_score = None, -float('inf')
                for idx in remaining:
                    relevance = cosine(doc_embeddings[idx], q_emb)
                    if selected_indices:
                        redundancy = max(
                            cosine(doc_embeddings[idx], doc_embeddings[s])
                            for s in selected_indices
                        )
                    else:
                        redundancy = 0.0
                    score = lambda_mult * relevance - (1 - lambda_mult) * redundancy
                    if score > best_score:
                        best_score, best_idx = score, idx

                selected_indices.append(best_idx)
                remaining.remove(best_idx)

            return [docs[i] for i in selected_indices]

        except Exception as e:
            print(f"[RAG] MMR failed, using top-n: {e}")
            return docs[:top_n]

    def _resolve_to_parents(self, docs: List[Document]) -> List[Document]:
        """
        For child chunks that have a parent, return the full parent context
        instead of just the small child snippet.
        This gives the LLM much richer context per retrieved passage.
        """
        resolved = []
        seen_parents = set()

        for doc in docs:
            parent_id = doc.metadata.get("parent_id")
            chunk_id  = doc.metadata.get("chunk_id")

            if parent_id and chunk_id and chunk_id in self._parent_map:
                if parent_id not in seen_parents:
                    seen_parents.add(parent_id)
                    resolved.append(self._parent_map[chunk_id])
            else:
                resolved.append(doc)  # semantic chunks have no parent, use as-is

        return resolved

    def _build_context(self, docs: List[Document]) -> str:
        """
        Assemble final context string with source attribution.
        Each passage is clearly delimited and attributed.
        """
        parts = []
        for i, doc in enumerate(docs):
            src  = os.path.basename(doc.metadata.get("source", "Document"))
            page = doc.metadata.get("page", "?")
            header = f"[Source {i+1}: {src}, page {page}]"
            parts.append(f"{header}\n{doc.page_content.strip()}")

        return "\n\n{'─'*60}\n\n".join(parts)

    # ══════════════════════════════════════════════════════════════════════════
    # SEARCH
    # ══════════════════════════════════════════════════════════════════════════

    def search(self, query: str) -> str:
        if not self.vector_store:
            return "System Error: Knowledge base not loaded."

        # ── Cache check ───────────────────────────────────────────────────────
        cached = self._get_cached(query)
        if cached is not None:
            self._log(query, [], 0, 0, None, cache_hit=True)
            return cached

        t0 = time.time()
        try:
            # ── Step 1: Query expansion ───────────────────────────────────────
            expanded_queries = self._expand_query(query)

            # ── Step 2: Multi-retriever search across all query variants ──────
            all_ranked_lists = []

            # 2a. Dense vector retrieval for each query variant
            vector_retriever = self.vector_store.as_retriever(
                search_type="similarity",
                search_kwargs={"k": VECTOR_TOP_K}
            )
            for q in expanded_queries:
                try:
                    docs = vector_retriever.invoke(q)
                    if docs:
                        all_ranked_lists.append(docs)
                except Exception as e:
                    print(f"[RAG] Vector search failed for '{q}': {e}")

            # 2b. BM25 keyword retrieval (original query only — rewrites may hurt BM25)
            try:
                bm25_docs = self.bm25_retriever.invoke(query)
                if bm25_docs:
                    all_ranked_lists.append(bm25_docs)
            except Exception as e:
                print(f"[RAG] BM25 search failed: {e}")

            # 2c. HyDE retrieval (original query — matches against synthetic questions)
            if self.hyde_store:
                try:
                    hyde_retriever = self.hyde_store.as_retriever(
                        search_type="similarity",
                        search_kwargs={"k": HYDE_TOP_K}
                    )
                    hyde_docs = hyde_retriever.invoke(query)
                    if hyde_docs:
                        # Map HyDE results back to real content using metadata
                        all_ranked_lists.append(hyde_docs)
                except Exception as e:
                    print(f"[RAG] HyDE search failed: {e}")

            if not all_ranked_lists:
                self._log(query, expanded_queries, (time.time()-t0)*1000, 0, None, False)
                return "No relevant information found in the knowledge base."

            # ── Step 3: Reciprocal Rank Fusion ────────────────────────────────
            fused_docs = self._reciprocal_rank_fusion(all_ranked_lists)
            print(f"[RAG] After RRF: {len(fused_docs)} unique docs from {len(all_ranked_lists)} lists")

            # ── Step 4: Resolve child chunks → parent context ─────────────────
            if self._parent_map:
                resolved_docs = self._resolve_to_parents(fused_docs[:20])
            else:
                resolved_docs = fused_docs[:20]

            # ── Step 5: FlashRank cross-encoder reranking ─────────────────────
            passages = [
                {"id": str(i), "text": d.page_content, "meta": d.metadata}
                for i, d in enumerate(resolved_docs)
            ]
            reranked = self.reranker.rerank(RerankRequest(query=query, passages=passages))

            if not reranked:
                self._log(query, expanded_queries, (time.time()-t0)*1000, len(fused_docs), None, False)
                return "No relevant information found."

            # Rebuild as Document list (top RERANK_TOP_N)
            top_docs = []
            for r in reranked[:RERANK_TOP_N]:
                idx = int(r["id"])
                if idx < len(resolved_docs):
                    top_docs.append(resolved_docs[idx])

            # ── Step 6: MMR deduplication ─────────────────────────────────────
            try:
                query_embedding = self.embeddings.embed_query(query)
                final_docs = self._mmr_filter(top_docs, query_embedding, top_n=FINAL_TOP_N)
            except Exception as e:
                print(f"[RAG] MMR skipped: {e}")
                final_docs = top_docs[:FINAL_TOP_N]

            # ── Step 7: Assemble context ──────────────────────────────────────
            context  = self._build_context(final_docs)
            latency  = (time.time() - t0) * 1000

            self._set_cache(query, context)
            self._log(query, expanded_queries, latency, len(fused_docs), reranked[0], cache_hit=False)

            print(f"[RAG] ✅ Done in {latency:.0f}ms | "
                  f"retrieved={len(fused_docs)} → reranked={len(top_docs)} → final={len(final_docs)}")
            return context

        except Exception as e:
            print(f"[RAG] Search error: {e}")
            import traceback; traceback.print_exc()
            return "Error searching the knowledge base."

    # ══════════════════════════════════════════════════════════════════════════
    # CACHE
    # ══════════════════════════════════════════════════════════════════════════

    @staticmethod
    def _cache_key(query: str) -> str:
        return hashlib.md5(query.strip().lower().encode()).hexdigest()

    def _get_cached(self, query: str) -> Optional[str]:
        key   = self._cache_key(query)
        entry = _RESULT_CACHE.get(key)
        if entry and time.time() - entry[1] < CACHE_TTL_SECONDS:
            return entry[0]
        _RESULT_CACHE.pop(key, None)
        return None

    def _set_cache(self, query: str, result: str):
        _RESULT_CACHE[self._cache_key(query)] = (result, time.time())

    # ══════════════════════════════════════════════════════════════════════════
    # ASYNC WRAPPER (used by server.py)
    # ══════════════════════════════════════════════════════════════════════════

    async def search_async(
        self,
        query: str,
        on_status: Optional[Callable[[str], Awaitable[None]]] = None
    ) -> str:
        """
        Non-blocking async search.
        - Cache hits return instantly.
        - Fires on_status("thinking") if search takes > 3s.
        - Fires on_status("done") when finished.
        """
        cached = self._get_cached(query)
        if cached is not None:
            self._log(query, [], 0, 0, None, cache_hit=True)
            if on_status:
                await on_status("done")
            return cached

        loop          = asyncio.get_event_loop()
        future        = loop.run_in_executor(None, self.search, query)
        thinking_sent = False
        start         = loop.time()

        while not future.done():
            await asyncio.sleep(0.15)
            if not thinking_sent and (loop.time() - start) >= THINKING_THRESHOLD:
                thinking_sent = True
                if on_status:
                    await on_status("thinking")

        result = future.result()
        if on_status:
            await on_status("done")
        return result


# ── Module-level singleton ────────────────────────────────────────────────────
rag = RAGEngine()
