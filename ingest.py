"""
Oliveboard Mentor — Knowledge Base Ingestion
Run this once to build all RAG indexes from your PDFs.

What it builds:
  1. Dense vector index        (chroma_db/)       — semantic similarity search
  2. HyDE vector index         (chroma_hyde/)     — question-to-passage matching
  3. Parent chunk store        (parent_chunks.pkl) — full context retrieval
  4. BM25 keyword index        (bm25_index.pkl)   — exact keyword matching

Usage:
    python ingest.py
    python ingest.py --folder path/to/pdfs
"""

import argparse
import time
from rag_engine import rag

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Oliveboard Mentor knowledge base")
    parser.add_argument("--folder", default="./data", help="Folder containing PDF files (default: ./data)")
    args = parser.parse_args()

    t0 = time.time()
    rag.build_knowledge_base(args.folder)
    total = time.time() - t0

    mins = int(total // 60)
    secs = int(total % 60)
    print(f"\n⏱  Total ingestion time: {mins}m {secs}s")
    print(f"\n🚀 Start the server with:")
    print(f"   uvicorn server:app --host 0.0.0.0 --port 8000\n")
