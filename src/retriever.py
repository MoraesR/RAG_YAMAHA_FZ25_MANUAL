"""Motor de Recuperação Híbrida (Etapa 4) — RAG Manual Yamaha Fazer FZ25 ABS (2025).

Combina busca semântica (ChromaDB + Gemini `gemini-embedding-001`) com busca
lexical exata (BM25Okapi) usando RRF (Reciprocal Rank Fusion) para retornar os
trechos mais relevantes do manual com rastreabilidade completa de página e seção.

Uso:
    python src/retriever.py "qual a calibragem dos pneus?"
    python src/retriever.py "óleo do motor 10W-40" --mode compare
    python src/retriever.py "luz de advertência do ABS" --top-k 5 --show-text
"""

from __future__ import annotations

import argparse
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from google import genai
from google.genai import types
from rank_bm25 import BM25Okapi

try:
    from src.index import (
        BM25_PATH,
        CHROMA_DIR,
        COLLECTION_NAME,
        EMBEDDING_MODEL,
        load_environment,
        tokenize_text,
    )
except ModuleNotFoundError:
    from index import (
        BM25_PATH,
        CHROMA_DIR,
        COLLECTION_NAME,
        EMBEDDING_MODEL,
        load_environment,
        tokenize_text,
    )

DEFAULT_TEST_QUERIES = [
    "qual a calibragem recomendada dos pneus?",
    "óleo do motor 10W-40",
    "como verificar e ajustar a folga da corrente de transmissão?",
    "o que significa a luz de advertência do ABS acesa?",
    "qual combustível usar etanol ou gasolina BlueFlex?",
]


@dataclass
class RetrievedChunk:
    """Representa um trecho recuperado do manual com metadados e rastreio de ranking."""

    chunk_id: str
    content: str
    page: int
    manual_page: str
    chapter: str
    section: str
    type: str
    has_warning: bool
    score: float
    vector_rank: int | None = None
    vector_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None

    @property
    def citation(self) -> str:
        """Retorna citação padronizada (ex.: `[p. 68 | Manual 7-20]`)."""
        if self.manual_page:
            return f"[p. {self.page} | Manual {self.manual_page}]"
        return f"[p. {self.page}]"


class HybridRetriever:
    """Recuperador híbrido (ChromaDB + BM25 + RRF) sobre os índices persistidos."""

    def __init__(
        self,
        chroma_dir: Path = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
        bm25_path: Path = BM25_PATH,
        embedding_model: str = EMBEDDING_MODEL,
        api_key: str | None = None,
    ) -> None:
        if not chroma_dir.exists():
            raise FileNotFoundError(
                f"Índice ChromaDB não encontrado em {chroma_dir}. Execute `python src/index.py`."
            )
        if not bm25_path.exists():
            raise FileNotFoundError(
                f"Índice BM25 não encontrado em {bm25_path}. Execute `python src/index.py --bm25-only`."
            )

        self.embedding_model = embedding_model
        self._api_key = api_key
        self._genai_client: genai.Client | None = None

        # Carrega coleção persistida do ChromaDB
        self._chroma_client = chromadb.PersistentClient(path=str(chroma_dir))
        self._collection = self._chroma_client.get_collection(name=collection_name)

        # Carrega índice lexical BM25 persistido
        with bm25_path.open("rb") as f:
            bm25_data: dict[str, Any] = pickle.load(f)

        self._bm25: BM25Okapi = bm25_data["bm25"]
        self._bm25_ids: list[str] = bm25_data["chunk_ids"]
        self._bm25_docs: list[str] = bm25_data["documents"]
        self._bm25_metas: list[dict[str, Any]] = bm25_data["metadatas"]

        # Mapa rápido chunk_id -> (content, metadata) para fusão RRF
        self._chunk_store: dict[str, tuple[str, dict[str, Any]]] = {
            cid: (doc, meta)
            for cid, doc, meta in zip(self._bm25_ids, self._bm25_docs, self._bm25_metas)
        }

    def _get_genai_client(self) -> genai.Client:
        """Inicializa o cliente Gemini sob demanda (evita erro se usar apenas BM25)."""
        if self._genai_client is None:
            api_key = self._api_key or load_environment()
            self._genai_client = genai.Client(api_key=api_key)
        return self._genai_client

    def _embed_query(self, query: str) -> list[float]:
        """Gera o embedding da pergunta usando `RETRIEVAL_QUERY`."""
        client = self._get_genai_client()
        response = client.models.embed_content(
            model=self.embedding_model,
            contents=query,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        return list(response.embeddings[0].values)

    @staticmethod
    def _build_chunk(
        chunk_id: str,
        content: str,
        meta: dict[str, Any],
        score: float,
        vector_rank: int | None = None,
        vector_score: float | None = None,
        bm25_rank: int | None = None,
        bm25_score: float | None = None,
    ) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=chunk_id,
            content=content,
            page=int(meta["page"]),
            manual_page=str(meta.get("manual_page", "")),
            chapter=str(meta.get("chapter", "")),
            section=str(meta.get("section", "")),
            type=str(meta.get("type", "text")),
            has_warning=bool(meta.get("has_warning", False)),
            score=score,
            vector_rank=vector_rank,
            vector_score=vector_score,
            bm25_rank=bm25_rank,
            bm25_score=bm25_score,
        )

    def search_vector(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Passo 2: busca semântica no ChromaDB (similaridade de cosseno)."""
        query_vec = self._embed_query(query)
        n_results = min(top_k, self._collection.count())

        res = self._collection.query(
            query_embeddings=[query_vec],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        results: list[RetrievedChunk] = []
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(
                res["ids"][0],
                res["documents"][0],
                res["metadatas"][0],
                res["distances"][0],
            ),
            start=1,
        ):
            sim = 1.0 - float(dist)
            results.append(
                self._build_chunk(
                    chunk_id=cid,
                    content=doc,
                    meta=meta,
                    score=sim,
                    vector_rank=rank,
                    vector_score=sim,
                )
            )
        return results

    def search_bm25(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Passo 3: busca lexical exata no BM25Okapi."""
        tokens = tokenize_text(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)
        ranked_indices = sorted(
            (i for i, s in enumerate(scores) if s > 0.0),
            key=lambda i: scores[i],
            reverse=True,
        )[:top_k]

        results: list[RetrievedChunk] = []
        for rank, idx in enumerate(ranked_indices, start=1):
            bm25_score = float(scores[idx])
            results.append(
                self._build_chunk(
                    chunk_id=self._bm25_ids[idx],
                    content=self._bm25_docs[idx],
                    meta=self._bm25_metas[idx],
                    score=bm25_score,
                    bm25_rank=rank,
                    bm25_score=bm25_score,
                )
            )
        return results

    def search_hybrid(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 15,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> list[RetrievedChunk]:
        """Passo 4: funde buscas vetorial e BM25 via Reciprocal Rank Fusion (RRF)."""
        pool_k = max(candidate_k, top_k)
        vector_hits = self.search_vector(query=query, top_k=pool_k)
        bm25_hits = self.search_bm25(query=query, top_k=pool_k)

        rrf_scores: dict[str, float] = {}
        vec_info: dict[str, tuple[int, float]] = {}
        bm25_info: dict[str, tuple[int, float]] = {}
        fallback_store: dict[str, tuple[str, dict[str, Any]]] = {}

        for hit in vector_hits:
            assert hit.vector_rank is not None and hit.vector_score is not None
            vec_info[hit.chunk_id] = (hit.vector_rank, hit.vector_score)
            rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + (
                vector_weight / (rrf_k + hit.vector_rank)
            )
            fallback_store[hit.chunk_id] = (
                hit.content,
                {
                    "page": hit.page,
                    "manual_page": hit.manual_page,
                    "chapter": hit.chapter,
                    "section": hit.section,
                    "type": hit.type,
                    "has_warning": hit.has_warning,
                },
            )

        for hit in bm25_hits:
            assert hit.bm25_rank is not None and hit.bm25_score is not None
            bm25_info[hit.chunk_id] = (hit.bm25_rank, hit.bm25_score)
            rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + (
                bm25_weight / (rrf_k + hit.bm25_rank)
            )

        ordered_ids = sorted(
            rrf_scores.keys(),
            key=lambda cid: (
                rrf_scores[cid],
                vec_info[cid][1] if cid in vec_info else -1.0,
            ),
            reverse=True,
        )[:top_k]

        fused: list[RetrievedChunk] = []
        for cid in ordered_ids:
            content, meta = self._chunk_store.get(cid) or fallback_store[cid]
            v_rank, v_score = vec_info.get(cid, (None, None))
            b_rank, b_score = bm25_info.get(cid, (None, None))
            fused.append(
                self._build_chunk(
                    chunk_id=cid,
                    content=content,
                    meta=meta,
                    score=rrf_scores[cid],
                    vector_rank=v_rank,
                    vector_score=v_score,
                    bm25_rank=b_rank,
                    bm25_score=b_score,
                )
            )

        return fused

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
        candidate_k: int = 15,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        """Interface unificada de busca (`hybrid`, `vector` ou `bm25`)."""
        if mode == "hybrid":
            return self.search_hybrid(
                query=query,
                top_k=top_k,
                candidate_k=candidate_k,
                rrf_k=rrf_k,
            )
        if mode == "vector":
            return self.search_vector(query=query, top_k=top_k)
        if mode == "bm25":
            return self.search_bm25(query=query, top_k=top_k)
        raise ValueError(f"Modo de busca inválido: {mode!r}. Use 'hybrid', 'vector' ou 'bm25'.")


def print_results(
    title: str,
    results: list[RetrievedChunk],
    show_text: bool = False,
) -> None:
    """Exibe resultados formatados no terminal para inspeção manual."""
    print(f"  [{title}]")
    if not results:
        print("    (nenhum resultado encontrado)")
        return

    for rank, item in enumerate(results, start=1):
        vec_tag = f"vec=#{item.vector_rank}({item.vector_score:.3f})" if item.vector_rank else "vec=-"
        bm25_tag = f"bm25=#{item.bm25_rank}({item.bm25_score:.2f})" if item.bm25_rank else "bm25=-"
        warn_tag = " [ALERTA]" if item.has_warning else ""

        print(
            f"    {rank}. score={item.score:.4f} | {item.citation} | {item.chunk_id} | "
            f"{item.section}{warn_tag} | {vec_tag}, {bm25_tag}"
        )
        if show_text:
            indented = "\n".join(f"       {line}" for line in item.content.splitlines())
            print(indented)
            print()
        else:
            snippet = " ".join(item.content.split())[:115]
            print(f"       -> {snippet}...")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Busca Híbrida (ChromaDB + BM25 + RRF) no Manual Yamaha FZ25 ABS."
    )
    parser.add_argument(
        "query",
        nargs="?",
        default="",
        help="Pergunta para consultar no manual. Se omitida, roda bateria de testes padrão.",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "vector", "bm25", "compare"],
        default="hybrid",
        help="Modo de busca: hybrid (padrão), vector, bm25 ou compare (lado a lado).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Quantidade de trechos retornados (padrão: 5).",
    )
    parser.add_argument(
        "--show-text",
        action="store_true",
        help="Exibe o texto completo de cada chunk recuperado.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    retriever = HybridRetriever()
    queries = [args.query] if args.query else DEFAULT_TEST_QUERIES

    for q in queries:
        print(f'\n🔎 Pergunta: "{q}"')
        if args.mode == "compare":
            print_results("Híbrido (RRF)", retriever.search_hybrid(q, top_k=args.top_k), args.show_text)
            print_results("Vetorial (ChromaDB)", retriever.search_vector(q, top_k=args.top_k), args.show_text)
            print_results("Lexical (BM25)", retriever.search_bm25(q, top_k=args.top_k), args.show_text)
        else:
            label = {
                "hybrid": "Híbrido (RRF)",
                "vector": "Vetorial (ChromaDB)",
                "bm25": "Lexical (BM25)",
            }[args.mode]
            hits = retriever.search(q, mode=args.mode, top_k=args.top_k)
            print_results(label, hits, show_text=args.show_text)


if __name__ == "__main__":
    main()
