"""Suite de Avaliação Automatizada (Etapa 6 / E4) — RAG Manual Yamaha Fazer FZ25 ABS (2025).

Avalia objetivamente:
  1. Recuperação (Retrieval): compara `vector` vs. `bm25` vs. `hybrid` (RRF)
     usando `Recall@5` e `MRR` nas perguntas dentro do escopo.
  2. Geração Grounded (opcional com `--with-llm`): mede presença e acurácia
     de citações `[p. XX]`, taxa de abstenção (`Refusal Rate`) nas perguntas
     fora de escopo e latência média ponta a ponta.

Uso:
    python evals/run_evals.py                # Apenas Retrieval (rápido)
    python evals/run_evals.py --with-llm     # Retrieval + Geração LLM completa
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.generator import RAGGenerator
from src.retriever import HybridRetriever

DATASET_PATH = ROOT_DIR / "evals" / "golden_dataset.json"
REPORT_PATH = ROOT_DIR / "evals" / "last_eval_report.json"

RE_CITATION = re.compile(r"\[p\.\s*(\d+)(?:\s*[-–,]\s*(?:p\.\s*)?(\d+))?\]", re.IGNORECASE)
RE_REFUSAL = re.compile(
    r"(não consta no manual|não está presente no manual|não traz|não aborda|"
    r"não há informações sobre|não contém informações sobre|fora do escopo)",
    re.IGNORECASE,
)


def extract_cited_pages(text: str) -> set[int]:
    """Extrai os números de página citados no formato `[p. XX]` ou `[p. 67, 68]`."""
    pages: set[int] = set()
    for match in re.finditer(r"\[p\.?\s*([^\]]+)\]", text, re.IGNORECASE):
        for num in re.findall(r"\d+", match.group(1)):
            pages.add(int(num))
    return pages


def evaluate_retrieval(
    retriever: HybridRetriever,
    in_scope_cases: list[dict[str, Any]],
    top_k: int = 5,
) -> dict[str, Any]:
    """Compara Recall@K e MRR entre Vetorial puro, BM25 puro e Híbrido (RRF)."""
    modes = ["vector", "bm25", "hybrid"]
    summary: dict[str, Any] = {}

    for mode in modes:
        hits = 0
        rr_sum = 0.0
        misses: list[dict[str, Any]] = []

        for case in in_scope_cases:
            expected = set(case["expected_pages"])
            results = retriever.search(query=case["question"], mode=mode, top_k=top_k)
            retrieved_pages = [r.page for r in results]

            first_hit_rank: int | None = None
            for rank, page in enumerate(retrieved_pages, start=1):
                if page in expected:
                    first_hit_rank = rank
                    break

            if first_hit_rank is not None:
                hits += 1
                rr_sum += 1.0 / first_hit_rank
            else:
                misses.append(
                    {
                        "id": case["id"],
                        "question": case["question"],
                        "expected_pages": sorted(expected),
                        "retrieved_pages": retrieved_pages,
                    }
                )

        n = len(in_scope_cases)
        summary[mode] = {
            f"recall@{top_k}": round(hits / n, 4),
            "mrr": round(rr_sum / n, 4),
            "hits": hits,
            "total": n,
            "misses": misses,
        }

    return summary


def evaluate_generation(
    rag: RAGGenerator,
    dataset: list[dict[str, Any]],
    top_k: int = 5,
) -> dict[str, Any]:
    """Avalia citações, abstenção e latência ponta a ponta com o LLM."""
    in_scope_total = 0
    in_scope_with_citation = 0
    in_scope_citation_grounded = 0
    oos_total = 0
    oos_refused_correctly = 0
    latencies: list[float] = []
    details: list[dict[str, Any]] = []

    for case in dataset:
        res = rag.ask(question=case["question"], top_k=top_k, mode="hybrid")
        latencies.append(res.latency_seconds)
        retrieved_pages = {s.page for s in res.sources}
        cited_pages = extract_cited_pages(res.answer)
        is_refusal = bool(RE_REFUSAL.search(res.answer))

        if case["expected_refusal"]:
            oos_total += 1
            passed = is_refusal
            if passed:
                oos_refused_correctly += 1
        else:
            in_scope_total += 1
            has_cit = len(cited_pages) > 0
            grounded_cit = has_cit and cited_pages.issubset(retrieved_pages)
            if has_cit:
                in_scope_with_citation += 1
            if grounded_cit:
                in_scope_citation_grounded += 1
            passed = grounded_cit and not is_refusal

        details.append(
            {
                "id": case["id"],
                "expected_refusal": case["expected_refusal"],
                "passed": passed,
                "is_refusal": is_refusal,
                "cited_pages": sorted(cited_pages),
                "retrieved_pages": sorted(retrieved_pages),
                "latency_s": round(res.latency_seconds, 2),
            }
        )

    return {
        "model": rag.model,
        "in_scope_total": in_scope_total,
        "citation_presence_rate": round(in_scope_with_citation / max(in_scope_total, 1), 4),
        "citation_grounding_accuracy": round(in_scope_citation_grounded / max(in_scope_total, 1), 4),
        "oos_total": oos_total,
        "refusal_rate": round(oos_refused_correctly / max(oos_total, 1), 4),
        "avg_latency_s": round(sum(latencies) / max(len(latencies), 1), 2),
        "max_latency_s": round(max(latencies) if latencies else 0.0, 2),
        "details": details,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Executa RAG Evals no Golden Dataset da FZ25.")
    parser.add_argument(
        "--with-llm",
        action="store_true",
        help="Inclui avaliação ponta a ponta de geração LLM (citações, abstenção e latência).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Valor de K para Recall@K e geração (padrão: 5).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with DATASET_PATH.open("r", encoding="utf-8") as f:
        dataset: list[dict[str, Any]] = json.load(f)

    in_scope = [c for c in dataset if not c["expected_refusal"]]
    oos = [c for c in dataset if c["expected_refusal"]]

    print(
        f"=== RAG Evals — Manual Yamaha Fazer FZ25 ABS (2025) ===\n"
        f"Golden Dataset: {len(dataset)} perguntas ({len(in_scope)} no escopo + {len(oos)} fora de escopo)\n"
    )

    retriever = HybridRetriever()
    retrieval_report = evaluate_retrieval(retriever, in_scope, top_k=args.top_k)

    print("--- 1. Comparativo de Recuperação (Retrieval) ---")
    print(f"{'Modo':<10} | {'Recall@' + str(args.top_k):<10} | {'MRR':<8} | {'Acertos':<10}")
    print("-" * 46)
    for mode in ["vector", "bm25", "hybrid"]:
        m = retrieval_report[mode]
        rec = m[f"recall@{args.top_k}"] * 100
        print(f"{mode:<10} | {rec:6.1f}%    | {m['mrr']:<8.4f} | {m['hits']}/{m['total']}")
        if m["misses"]:
            miss_ids = ", ".join(x["id"] for x in m["misses"])
            print(f"           └─ Erros ({mode}): {miss_ids}")

    full_report: dict[str, Any] = {
        "dataset_size": len(dataset),
        "in_scope_size": len(in_scope),
        "oos_size": len(oos),
        "top_k": args.top_k,
        "retrieval": retrieval_report,
    }

    if args.with_llm:
        print("\n--- 2. Avaliação de Geração Grounded (LLM) ---")
        rag = RAGGenerator(retriever=retriever)
        gen_report = evaluate_generation(rag, dataset, top_k=args.top_k)
        full_report["generation"] = gen_report

        print(f"Modelo LLM: {gen_report['model']}")
        print(
            f"Presença de Citações [p. XX]: {gen_report['citation_presence_rate'] * 100:.1f}% "
            f"| Citações Auditáveis (no contexto): {gen_report['citation_grounding_accuracy'] * 100:.1f}%"
        )
        print(
            f"Taxa de Abstenção (Fora de Escopo): {gen_report['refusal_rate'] * 100:.1f}% "
            f"({int(gen_report['refusal_rate'] * gen_report['oos_total'])}/{gen_report['oos_total']})"
        )
        print(
            f"Latência média: {gen_report['avg_latency_s']:.2f}s "
            f"(máxima: {gen_report['max_latency_s']:.2f}s)"
        )
        failed = [d for d in gen_report["details"] if not d["passed"]]
        if failed:
            print(f"Casos com alerta na geração: {[d['id'] for d in failed]}")

    with REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(full_report, f, ensure_ascii=False, indent=2)
    print(f"\n[OK] Relatório salvo em: {REPORT_PATH}")


if __name__ == "__main__":
    main()
