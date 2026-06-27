"""
Quick end-to-end RAG test with Claude.

Usage:
    1. Put your key in api/.env  ->  ANTHROPIC_API_KEY=sk-ant-...
    2. python test_rag_claude.py

Only needs: retriever + generator + anthropic (all already installed).
No web server required.
"""
import logging
import os
import sys
from pathlib import Path

logging.disable(logging.INFO)
sys.path.append(str(Path(__file__).parent))

# Load api/.env so ANTHROPIC_API_KEY / MODEL_* are available
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / "api" / ".env")

from rag.retriever import DocumentRetriever
from rag.generator import ProductionRAGGenerator

if not os.getenv("ANTHROPIC_API_KEY"):
    sys.exit("ERROR: set ANTHROPIC_API_KEY in api/.env first.")

retriever = DocumentRetriever(
    vector_store_path=os.getenv("VECTOR_STORE_PATH", "vectorstore"),
    embedding_model=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
    top_k=int(os.getenv("TOP_K", "4")),
)
if not retriever.vectorstore:
    sys.exit("ERROR: no vector store. Run: python rag/ingest.py --data_path data/hr")

generator = ProductionRAGGenerator(
    retriever=retriever,
    model_type="anthropic",
    model_name=os.getenv("MODEL_NAME", "claude-opus-4-8"),
    max_tokens=int(os.getenv("MAX_TOKENS", "1024")),
    top_k=int(os.getenv("TOP_K", "4")),
    timeout_seconds=float(os.getenv("TIMEOUT_SECONDS", "60")),
)

questions = [
    "How many days of annual leave do employees get?",
    "What is the maternity and paternity leave policy?",
    "When and how is salary paid?",
    "What is the company's policy on the meaning of life?",  # should refuse: not in docs
]

for q in questions:
    print("\n" + "=" * 70)
    print("Q:", q)
    r = generator.generate(q, return_sources=True)
    print("\nA:", r.answer)
    print(f"\n[confidence={r.confidence_score:.2f}  sources={len(r.sources)}  "
          f"{r.processing_time_ms:.0f}ms]")
    for s in r.sources[:2]:
        print(f"   - {s.source}")
