import streamlit as st
from rag_engine import EnterpriseRAGEngine

st.set_page_config(
    page_title="Enterprise AI Knowledge Assistant",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Enterprise AI Knowledge Assistant (Hybrid RAG + Reranker)")
st.caption("Dense Embeddings + BM25 Hybrid Search • Cross-Encoder Reranking • Claim-Level Hallucination Audit")


@st.cache_resource
def get_engine():
    return EnterpriseRAGEngine(persist_dir="./chroma_db")


engine = get_engine()

with st.sidebar:
    st.header("1. Document Ingestion")
    uploaded_files = st.file_uploader(
        "Upload PDFs, Research Papers, or Policies",
        type=["pdf"],
        accept_multiple_files=True,
    )
    chunk_size = st.slider("Chunk Size (chars)", 300, 1200, 600, step=100)
    chunk_overlap = st.slider("Chunk Overlap (chars)", 0, 300, 100, step=25)

    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        if st.button("Index PDFs", type="primary", use_container_width=True) and uploaded_files:
            with st.spinner("Embedding & indexing..."):
                added = engine.ingest_pdfs(uploaded_files, chunk_size, chunk_overlap)
                st.success(f"Added {added} chunks!")
    with col_btn2:
        if st.button("Reset DB", use_container_width=True):
            engine.reset_database()
            st.warning("Knowledge base cleared.")

    st.metric("Total Indexed Chunks", len(engine.corpus_docs))

    st.divider()
    st.header("2. Retrieval Pipeline Settings")
    retrieval_mode = st.selectbox(
        "Retrieval Strategy",
        options=["hybrid_rerank", "hybrid", "dense"],
        format_func=lambda x: {
            "hybrid_rerank": "Hybrid (Dense + BM25) + Cross-Encoder Rerank",
            "hybrid": "Hybrid (Dense + BM25 RRF only)",
            "dense": "Pure Vector Search (Baseline)",
        }[x],
    )
    alpha = st.slider(
        "Hybrid Weight α (1.0 = Pure Vector, 0.0 = Pure BM25)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1,
    )
    top_k = st.slider("Final Context Chunks (Top-K)", 2, 8, 4)

query = st.text_input(
    "Ask a question across your enterprise documents:",
    placeholder="e.g., What are the SLA uptime guarantees and data retention policies?",
)

if st.button("Run Enterprise Search & Audit", type="primary") and query:
    if len(engine.corpus_docs) == 0:
        st.error("Knowledge base is empty. Upload and index at least one PDF in the sidebar.")
    else:
        with st.spinner("Running Hybrid Retrieval, Cross-Encoder Reranking, Generation & Hallucination Audit..."):
            retrieved = engine.retrieve(
                query=query,
                top_k_candidates=12,
                top_k_final=top_k,
                mode=retrieval_mode,
                alpha=alpha,
            )
            answer, context_str = engine.generate_answer(query, retrieved)
            audit = engine.evaluate_hallucination(answer, context_str)

        left_col, right_col = st.columns([1.8, 1.2])

        with left_col:
            st.subheader("Synthesized Answer with Citations")
            st.markdown(answer)

            st.subheader("Retrieved & Reranked Evidence Passages")
            for idx, item in enumerate(retrieved, start=1):
                meta = item["meta"]
                ce_str = f" | Rerank: {item['rerank_score']:.3f}" if item["rerank_score"] is not None else ""
                header = (
                    f"[{idx}] {meta['source']} (Page {meta['page']}) — "
                    f"Dense Rank: {item['dense_rank']} | BM25 Rank: {item['bm25_rank']}{ce_str}"
                )
                with st.expander(header, expanded=(idx == 1)):
                    st.write(item["text"])

        with right_col:
            st.subheader("Hallucination & Faithfulness Audit")
            f_score = float(audit.get("faithfulness_score", 0.0))
            verdict = audit.get("verdict", "Unknown")

            st.metric("Faithfulness Score", f"{f_score * 100:.0f}%", delta=verdict)
            st.info(audit.get("summary", ""))

            claims = audit.get("claims", [])
            if claims:
                st.markdown("**Atomic Claim Verification:**")
                for c in claims:
                    icon = "✅" if c.get("supported") else "❌"
                    st.markdown(f"{icon} **{c.get('claim')}**")
                    st.caption(f"Evidence: {c.get('evidence')}")
