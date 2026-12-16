"""Interface Web Streamlit (Etapa 6 / E5) — RAG Manual Yamaha Fazer FZ25 ABS (2025).

Interface de chat local para consultar o manual oficial da FZ25 ABS (2025),
exibindo respostas fundamentadas com citações `[p. XX]`, alertas de segurança
destacados e painel expansível com os trechos originais auditáveis.

Uso:
    streamlit run src/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.generator import DEFAULT_LLM_MODEL, DEFAULT_TEMPERATURE, RAGGenerator
from src.retriever import HybridRetriever

QUICK_QUESTIONS = [
    "Qual a calibragem recomendada dos pneus da FZ25?",
    "Como verificar e ajustar a folga da corrente de transmissão?",
    "O que significa quando a luz de advertência do ABS permanece acesa?",
    "Qual combustível devo usar (etanol ou gasolina)?",
    "Como verificar e trocar o óleo do motor e o filtro de óleo?",
    "Qual o preço médio do kit relação em Manaus? (teste de abstenção)",
]


@st.cache_resource(show_spinner="Carregando índices ChromaDB e BM25...")
def load_retriever() -> HybridRetriever:
    return HybridRetriever()


def get_generator(model: str, temperature: float) -> RAGGenerator:
    retriever = load_retriever()
    return RAGGenerator(retriever=retriever, model=model, temperature=temperature)


def render_sources(sources: list[dict], meta_line: str) -> None:
    st.caption(meta_line)
    with st.expander(f"📚 Ver trechos originais do manual ({len(sources)} fontes)"):
        for idx, src in enumerate(sources, start=1):
            warn_badge = " ⚠️ **ALERTA**" if src["has_warning"] else ""
            vec_info = (
                f"vec=#{src['vector_rank']} ({src['vector_score']:.3f})"
                if src["vector_rank"]
                else "vec=—"
            )
            bm25_info = (
                f"bm25=#{src['bm25_rank']} ({src['bm25_score']:.2f})"
                if src["bm25_rank"]
                else "bm25=—"
            )
            st.markdown(
                f"**{idx}. {src['citation']} — {src['section']}**{warn_badge}  \n"
                f"`{src['chunk_id']}` | score `{src['score']:.4f}` | {vec_info} | {bm25_info}"
            )
            st.code(src["content"], language="text")


def main() -> None:
    st.set_page_config(
        page_title="RAG — Manual Yamaha Fazer FZ25 ABS (2025)",
        page_icon="🏍️",
        layout="wide",
    )

    st.title("🏍️ Assistente Técnico — Manual Yamaha Fazer FZ25 ABS (2025)")
    st.caption(
        "Respostas baseadas exclusivamente no manual oficial (118 páginas), "
        "com busca híbrida (ChromaDB + BM25 + RRF), citações `[p. XX]` e guardrails de segurança."
    )

    with st.sidebar:
        st.header("⚙️ Configurações")
        mode = st.selectbox(
            "Modo de recuperação",
            options=["hybrid", "vector", "bm25"],
            index=0,
            help="Híbrido (RRF) combina busca semântica (ChromaDB) e lexical exata (BM25).",
        )
        top_k = st.slider("Trechos recuperados (top-k)", min_value=3, max_value=8, value=5)
        model = st.text_input("Modelo Gemini (LLM)", value=DEFAULT_LLM_MODEL)
        temperature = st.slider(
            "Temperatura (fidelidade)",
            min_value=0.0,
            max_value=0.3,
            value=float(DEFAULT_TEMPERATURE),
            step=0.05,
        )

        st.divider()
        st.subheader("💡 Perguntas rápidas")
        selected_quick: str | None = None
        for q in QUICK_QUESTIONS:
            clean_q = q.replace(" (teste de abstenção)", "")
            if st.button(q, use_container_width=True):
                selected_quick = clean_q

        st.divider()
        if st.button("🗑️ Limpar conversa", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_sources(msg["sources"], msg.get("meta_line", ""))

    user_prompt = st.chat_input("Pergunte algo sobre a Yamaha Fazer FZ25 ABS (2025)...")
    question = selected_quick or user_prompt

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Consultando o manual da FZ25..."):
                rag = get_generator(model=model, temperature=temperature)
                result = rag.ask(question=question, top_k=top_k, mode=mode)

            st.markdown(result.answer)
            sources_serialized = [
                {
                    "chunk_id": s.chunk_id,
                    "citation": s.citation,
                    "section": s.section,
                    "has_warning": s.has_warning,
                    "score": s.score,
                    "vector_rank": s.vector_rank,
                    "vector_score": s.vector_score,
                    "bm25_rank": s.bm25_rank,
                    "bm25_score": s.bm25_score,
                    "content": s.content,
                }
                for s in result.sources
            ]
            meta_line = (
                f"Modo: `{result.retrieval_mode}` | Modelo: `{result.model}` | "
                f"Tempo: `{result.latency_seconds:.2f}s`"
            )
            render_sources(sources_serialized, meta_line)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result.answer,
                    "sources": sources_serialized,
                    "meta_line": meta_line,
                }
            )


if __name__ == "__main__":
    main()
