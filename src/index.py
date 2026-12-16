"""Pipeline de Vetorização e Indexação (Etapa 3) — RAG Manual Yamaha Fazer FZ25 ABS (2025).

Carrega os chunks estruturados de `data/processed/chunks.json`, gera embeddings
via Gemini API (`gemini-embedding-001`) e persiste os índices vetorial (ChromaDB)
e lexical (BM25) em `data/index/`.

Uso:
    python src/index.py
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"
CHUNKS_PATH = ROOT_DIR / "data" / "processed" / "chunks.json"
INDEX_DIR = ROOT_DIR / "data" / "index"
CHROMA_DIR = INDEX_DIR / "chroma"
BM25_PATH = INDEX_DIR / "bm25.pkl"

COLLECTION_NAME = "fz25_manual"
EMBEDDING_MODEL = "gemini-embedding-001"
BATCH_SIZE = 50

REQUIRED_CHUNK_FIELDS = {
    "chunk_id",
    "seq_id",
    "page",
    "manual_page",
    "chapter",
    "section",
    "type",
    "has_warning",
    "content",
}

RE_TECH_TOKEN = re.compile(r"[a-z0-9]+(?:[-.,][a-z0-9]+)*")


def tokenize_text(text: str) -> list[str]:
    """Tokenizador para texto técnico em PT-BR (compartilhado entre indexação e busca BM25).

    Normaliza minúsculas e remove acentos, preservando códigos e medidas técnicas
    como `10w-40`, `y-connect`, `1,35`, `0.8` e `7-22`, enquanto separa termos
    unidos por barra (`etanol/gasolina` -> `etanol`, `gasolina`).
    """
    normalized = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    return RE_TECH_TOKEN.findall(without_accents)


def load_environment(env_path: Path = ENV_PATH) -> str:
    """Carrega variáveis do .env e valida a presença da GEMINI_API_KEY."""
    load_dotenv(dotenv_path=env_path)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError(
            f"GEMINI_API_KEY não encontrada ou vazia. Verifique o arquivo: {env_path}"
        )
    return api_key


def load_chunks(chunks_path: Path = CHUNKS_PATH) -> list[dict[str, Any]]:
    """Carrega e valida a integridade dos chunks gerados na Etapa 2."""
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Arquivo de chunks não encontrado em: {chunks_path}. "
            "Execute `python src/ingest.py` antes."
        )

    with chunks_path.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    if not isinstance(chunks, list) or not chunks:
        raise ValueError("`chunks.json` está vazio ou em formato inválido.")

    seen_ids: set[str] = set()
    for idx, chunk in enumerate(chunks):
        missing = REQUIRED_CHUNK_FIELDS - set(chunk.keys())
        if missing:
            raise ValueError(f"Chunk #{idx} sem campos obrigatórios: {sorted(missing)}")

        cid = str(chunk["chunk_id"]).strip()
        if not cid:
            raise ValueError(f"Chunk #{idx} possui `chunk_id` vazio.")
        if cid in seen_ids:
            raise ValueError(f"`chunk_id` duplicado detectado: {cid}")
        seen_ids.add(cid)

        if not str(chunk["content"]).strip():
            raise ValueError(f"Chunk `{cid}` possui `content` vazio.")

    return chunks


def prepare_index_dir(index_dir: Path = INDEX_DIR) -> None:
    """Garante que o diretório de saída dos índices exista."""
    index_dir.mkdir(parents=True, exist_ok=True)


def generate_embeddings(
    chunks: list[dict[str, Any]],
    api_key: str,
    model: str = EMBEDDING_MODEL,
    batch_size: int = BATCH_SIZE,
) -> list[list[float]]:
    """Etapa 3 (Passo 2): gera embeddings em lote via Gemini API para indexação."""
    client = genai.Client(api_key=api_key)
    all_embeddings: list[list[float]] = []
    total = len(chunks)
    total_batches = (total + batch_size - 1) // batch_size

    for batch_num, start in enumerate(range(0, total, batch_size), start=1):
        batch = chunks[start : start + batch_size]
        texts = [c["content"] for c in batch]

        response = client.models.embed_content(
            model=model,
            contents=texts,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )

        if not response.embeddings or len(response.embeddings) != len(texts):
            raise RuntimeError(
                f"Lote {batch_num}/{total_batches} retornou quantidade inesperada de embeddings."
            )

        batch_vectors = [list(emb.values) for emb in response.embeddings]
        all_embeddings.extend(batch_vectors)
        print(
            f"     Lote {batch_num}/{total_batches}: {len(batch_vectors)} embeddings gerados "
            f"({len(all_embeddings)}/{total})"
        )

    if len(all_embeddings) != total:
        raise RuntimeError(
            f"Total de embeddings ({len(all_embeddings)}) difere do total de chunks ({total})."
        )

    return all_embeddings


def build_chunk_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
    """Normaliza os metadados de um chunk para persistência nos índices."""
    return {
        "seq_id": int(chunk["seq_id"]),
        "page": int(chunk["page"]),
        "manual_page": str(chunk["manual_page"] or ""),
        "chapter": str(chunk["chapter"]),
        "section": str(chunk["section"]),
        "type": str(chunk["type"]),
        "has_warning": bool(chunk["has_warning"]),
        "char_count": int(chunk.get("char_count", len(chunk["content"]))),
    }


def build_chroma_index(
    chunks: list[dict[str, Any]],
    embeddings: list[list[float]],
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> int:
    """Etapa 3 (Passo 3): persiste vetores, textos e metadados no ChromaDB."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))

    # Garante idempotência: recria a coleção limpa a cada reindexação
    existing_names = {col.name for col in client.list_collections()}
    if collection_name in existing_names:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": EMBEDDING_MODEL,
        },
    )

    ids = [str(c["chunk_id"]) for c in chunks]
    documents = [str(c["content"]) for c in chunks]
    metadatas = [build_chunk_metadata(c) for c in chunks]

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return collection.count()


def build_bm25_index(
    chunks: list[dict[str, Any]],
    bm25_path: Path = BM25_PATH,
) -> dict[str, Any]:
    """Etapa 3 (Passo 4): constrói e persiste o índice lexical BM25Okapi em disco."""
    bm25_path.parent.mkdir(parents=True, exist_ok=True)

    documents = [str(c["content"]) for c in chunks]
    tokenized_corpus = [tokenize_text(doc) for doc in documents]
    bm25 = BM25Okapi(tokenized_corpus)

    payload = {
        "bm25": bm25,
        "chunk_ids": [str(c["chunk_id"]) for c in chunks],
        "documents": documents,
        "metadatas": [build_chunk_metadata(c) for c in chunks],
        "corpus_size": len(chunks),
    }

    with bm25_path.open("wb") as f:
        pickle.dump(payload, f)

    total_tokens = sum(len(toks) for toks in tokenized_corpus)
    vocab_size = len({tok for toks in tokenized_corpus for tok in toks})
    return {
        "corpus_size": len(chunks),
        "total_tokens": total_tokens,
        "vocab_size": vocab_size,
        "file_size_bytes": bm25_path.stat().st_size,
    }


DEFAULT_SMOKE_QUERIES = [
    "calibragem dos pneus",
    "óleo do motor 10W-40",
    "luz de advertência do ABS acesa",
]


def run_smoke_test(
    queries: list[str],
    api_key: str,
    top_k: int = 3,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    bm25_path: Path = BM25_PATH,
) -> None:
    """Etapa 3 (Passo 5): valida ChromaDB e BM25 com consultas reais no manual."""
    if not chroma_dir.exists():
        raise FileNotFoundError(
            f"Índice ChromaDB não encontrado em {chroma_dir}. Execute `python src/index.py` antes."
        )
    if not bm25_path.exists():
        raise FileNotFoundError(
            f"Índice BM25 não encontrado em {bm25_path}. Execute `python src/index.py --bm25-only` antes."
        )

    chroma_client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = chroma_client.get_collection(name=collection_name)

    with bm25_path.open("rb") as f:
        bm25_data = pickle.load(f)

    bm25: BM25Okapi = bm25_data["bm25"]
    bm25_metas: list[dict[str, Any]] = bm25_data["metadatas"]
    bm25_ids: list[str] = bm25_data["chunk_ids"]
    bm25_docs: list[str] = bm25_data["documents"]

    genai_client = genai.Client(api_key=api_key)

    print("=== Etapa 3 — Passo 5: Smoke Test dos Índices ===")
    print(f"[OK] ChromaDB (`{collection_name}`): {collection.count()} documentos")
    print(f"[OK] BM25 (`{bm25_path.name}`): {bm25_data['corpus_size']} documentos")

    for q in queries:
        print(f"\n🔎 Consulta: \"{q}\"")

        # 1. Busca vetorial no ChromaDB (com RETRIEVAL_QUERY)
        emb_resp = genai_client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=q,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        query_vec = list(emb_resp.embeddings[0].values)
        chroma_res = collection.query(
            query_embeddings=[query_vec],
            n_results=top_k,
            include=["metadatas", "distances", "documents"],
        )

        print("  [ChromaDB — Semântico]")
        for rank, (cid, meta, dist, doc) in enumerate(
            zip(
                chroma_res["ids"][0],
                chroma_res["metadatas"][0],
                chroma_res["distances"][0],
                chroma_res["documents"][0],
            ),
            start=1,
        ):
            sim = 1.0 - float(dist)
            snippet = " ".join(doc.split())[:110]
            print(
                f"    {rank}. sim={sim:.3f} | p.{meta['page']:>3} | {cid} | "
                f"{meta['section']} -> {snippet}..."
            )

        # 2. Busca lexical no BM25
        q_tokens = tokenize_text(q)
        scores = bm25.get_scores(q_tokens)
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        print(f"  [BM25 — Lexical | tokens={q_tokens}]")
        for rank, idx in enumerate(top_indices, start=1):
            meta = bm25_metas[idx]
            snippet = " ".join(bm25_docs[idx].split())[:110]
            print(
                f"    {rank}. score={scores[idx]:5.2f} | p.{meta['page']:>3} | {bm25_ids[idx]} | "
                f"{meta['section']} -> {snippet}..."
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Indexação híbrida (ChromaDB + BM25) do Manual Yamaha FZ25 ABS."
    )
    parser.add_argument(
        "--bm25-only",
        action="store_true",
        help="Reconstrói apenas o índice lexical BM25 sem chamar a Gemini API.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Executa o smoke test padrão nos índices ChromaDB e BM25 já persistidos.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="",
        help="Testa uma pergunta específica nos índices ChromaDB e BM25 já persistidos.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Quantidade de resultados exibidos por índice no smoke test (padrão: 3).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.verify or args.query:
        api_key = load_environment()
        queries = [args.query] if args.query else DEFAULT_SMOKE_QUERIES
        run_smoke_test(queries=queries, api_key=api_key, top_k=args.top_k)
        return

    print("=== Etapa 3 — Passo 1: Carregamento de Ambiente e Chunks ===")

    api_key = ""
    if not args.bm25_only:
        api_key = load_environment()
        print(
            f"[OK] .env carregado ({ENV_PATH.name}) | "
            f"GEMINI_API_KEY configurada ({len(api_key)} chars)"
        )
    else:
        print("[INFO] Modo --bm25-only ativo (pulando chamada à Gemini API)")

    chunks = load_chunks()
    prepare_index_dir()

    types_count = Counter(c["type"] for c in chunks)
    pages_covered = len({c["page"] for c in chunks})
    warnings_count = sum(1 for c in chunks if c["has_warning"])

    print(f"[OK] Chunks carregados e validados: {len(chunks)} chunks ({pages_covered} páginas)")
    print(f"     Distribuição por tipo: {dict(types_count)}")
    print(f"     Chunks com alertas de segurança: {warnings_count}")
    print(f"[OK] Diretório de índices pronto: {INDEX_DIR}")

    if not args.bm25_only:
        print(f"\n=== Etapa 3 — Passo 2: Geração de Embeddings ({EMBEDDING_MODEL}) ===")
        embeddings = generate_embeddings(chunks=chunks, api_key=api_key)
        dim = len(embeddings[0])
        print(f"[OK] {len(embeddings)} vetores gerados | Dimensão: {dim}")

        print(f"\n=== Etapa 3 — Passo 3: Persistência no ChromaDB ({COLLECTION_NAME}) ===")
        chroma_count = build_chroma_index(chunks=chunks, embeddings=embeddings)
        print(f"[OK] Coleção `{COLLECTION_NAME}` persistida: {chroma_count} documentos")
        print(f"     Local: {CHROMA_DIR}")

    print("\n=== Etapa 3 — Passo 4: Índice Lexical BM25 (rank-bm25) ===")
    bm25_stats = build_bm25_index(chunks=chunks)
    print(
        f"[OK] Índice BM25 persistido: {bm25_stats['corpus_size']} documentos | "
        f"{bm25_stats['total_tokens']} tokens | "
        f"vocabulário: {bm25_stats['vocab_size']} termos únicos"
    )
    print(f"     Local: {BM25_PATH} ({bm25_stats['file_size_bytes'] / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
