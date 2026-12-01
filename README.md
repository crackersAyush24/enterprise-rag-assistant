# Enterprise AI Knowledge Assistant (Hybrid RAG + Cross-Encoder Reranker)

Local-first Retrieval-Augmented Generation (RAG) system built for Apple Silicon (macOS) featuring Dense + BM25 hybrid retrieval (RRF), Cross-Encoder reranking (BAAI/bge-reranker-base), inline source citations via local Ollama (llama3.1), and claim-level hallucination auditing.

## Quickstart

    pip install -r requirements.txt
    brew services start ollama && ollama pull llama3.1
    streamlit run app.py
