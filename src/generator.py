"""Motor de Geração Fundamentada (Etapa 5) — RAG Manual Yamaha Fazer FZ25 ABS (2025).

Integra o `HybridRetriever` (Etapa 4) ao LLM Gemini (`google-genai`) com
temperatura baixa e guardrails rígidos de segurança mecânica (RN01–RN03):
  - Resposta baseada EXCLUSIVAMENTE nos trechos recuperados do manual.
  - Citação obrigatória de página `[p. XX]` em especificações e procedimentos.
  - Preservação e destaque de alertas (`PERIGO`, `ADVERTÊNCIA`, `ATENÇÃO`).
  - Abstenção explícita quando a informação não constar no manual.

Uso:
    python src/generator.py "Qual a calibragem recomendada dos pneus?"
    python src/generator.py "Qual o preço do kit relação em Manaus?" --show-sources
    python src/generator.py --interactive
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types

try:
    from src.index import load_environment
    from src.retriever import HybridRetriever, RetrievedChunk
except ModuleNotFoundError:
    from index import load_environment
    from retriever import HybridRetriever, RetrievedChunk

DEFAULT_LLM_MODEL = os.getenv("GEMINI_LLM_MODEL", "gemini-3.5-flash-lite")
DEFAULT_TEMPERATURE = 0.1

SYSTEM_PROMPT = """Você é um assistente técnico especializado EXCLUSIVAMENTE no Manual do Proprietário da motocicleta Yamaha Fazer FZ25 ABS (modelo 2025, PT-BR).

REGRAS OBRIGATÓRIAS (GUARDRAILS DE SEGURANÇA MECÂNICA):
1. FIDELIDADE ESTRITA (RN01 — Zero Chute): Responda SOMENTE com base nos trechos do manual fornecidos no bloco CONTEXTO abaixo. Jamais use conhecimento prévio externo, nem estime ou deduza valores técnicos (calibragem, viscosidade/volume de óleo, folgas, torques, fluido de freio, fusíveis ou intervalos de revisão) que não estejam explicitamente escritos no contexto.
2. CITAÇÃO OBRIGATÓRIA (RF03): Sempre cite a página do PDF no formato `[p. XX]` (ex.: `[p. 68]`) após toda especificação numérica, procedimento ou afirmação técnica extraída do manual.
3. ALERTAS DE SEGURANÇA (RN02): Se os trechos recuperados contiverem avisos de `PERIGO`, `ADVERTÊNCIA` ou `ATENÇÃO` relacionados à pergunta, destaque-os explicitamente em uma seção `⚠️ Alertas de Segurança do Manual` com a página correspondente.
4. ABSTENÇÃO SEGURA (RF04): Se o contexto fornecido NÃO contiver a informação necessária para responder à pergunta (por exemplo: preços comerciais, oficinas, peças paralelas, preparação de motor, ou outras motos/anos), responda de forma clara e direta:
   "Essa informação não consta no Manual do Proprietário da Yamaha Fazer FZ25 ABS (2025) carregado na base."
   Não tente completar a resposta com suposições.
5. ESCOPO DE MODELO/ANO (RN03): Todas as informações referem-se exclusivamente à Yamaha Fazer FZ25 ABS (2025).
6. CLAREZA: Responda em português do Brasil, de forma objetiva, organizada (use tópicos quando houver múltiplos valores ou passos) e fiel às unidades exatas do manual (psi, kPa, mm, L, mL, N·m, km).
"""


@dataclass
class GeneratedAnswer:
    """Resultado completo de uma consulta RAG (resposta + fontes auditáveis)."""

    question: str
    answer: str
    sources: list[RetrievedChunk]
    model: str
    retrieval_mode: str
    latency_seconds: float
    prompt_tokens: int | None = None
    output_tokens: int | None = None


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Formata os trechos recuperados com tags explícitas de página, seção e alerta."""
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        warn_flag = " | CONTÉM ALERTA DE SEGURANÇA" if ch.has_warning else ""
        header = (
            f"--- TRECHO {idx} | {ch.citation} | "
            f"Capítulo: {ch.chapter} | Seção: {ch.section} | Tipo: {ch.type}{warn_flag} ---"
        )
        blocks.append(f"{header}\n{ch.content}")
    return "\n\n".join(blocks)


class RAGGenerator:
    """Pipeline RAG ponta a ponta: HybridRetriever (Etapa 4) + Gemini LLM (Etapa 5)."""

    def __init__(
        self,
        retriever: HybridRetriever | None = None,
        model: str = DEFAULT_LLM_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        api_key: str | None = None,
    ) -> None:
        self.api_key = api_key or load_environment()
        self.model = model
        self.temperature = temperature
        self.retriever = retriever or HybridRetriever(api_key=self.api_key)
        self._client = genai.Client(api_key=self.api_key)

    def ask(
        self,
        question: str,
        top_k: int = 5,
        mode: str = "hybrid",
    ) -> GeneratedAnswer:
        """Executa recuperação híbrida e geração fundamentada com citações."""
        t0 = time.perf_counter()

        sources = self.retriever.search(query=question, mode=mode, top_k=top_k)
        context_text = format_context(sources)

        user_prompt = (
            f"CONTEXTO DO MANUAL (Yamaha Fazer FZ25 ABS 2025):\n\n"
            f"{context_text}\n\n"
            f"---\n"
            f"PERGUNTA DO USUÁRIO:\n{question}\n\n"
            f"Responda em português seguindo estritamente as regras do sistema."
        )

        response = self._client.models.generate_content(
            model=self.model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=self.temperature,
            ),
        )

        elapsed = time.perf_counter() - t0
        answer_text = (response.text or "").strip()

        usage: Any = getattr(response, "usage_metadata", None)
        prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
        output_tokens = getattr(usage, "candidates_token_count", None) if usage else None

        return GeneratedAnswer(
            question=question,
            answer=answer_text,
            sources=sources,
            model=self.model,
            retrieval_mode=mode,
            latency_seconds=elapsed,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
        )


def print_answer(result: GeneratedAnswer, show_sources: bool = False) -> None:
    """Exibe a resposta fundamentada e, opcionalmente, os trechos auditáveis."""
    print(f'\n💬 Pergunta: "{result.question}"')
    print("-" * 72)
    print(result.answer)
    print("-" * 72)

    pages = ", ".join(ch.citation for ch in result.sources)
    tok_info = ""
    if result.prompt_tokens is not None and result.output_tokens is not None:
        tok_info = f" | tokens: in={result.prompt_tokens}, out={result.output_tokens}"

    print(
        f"📚 Fontes recuperadas ({result.retrieval_mode}, top-{len(result.sources)}): {pages}\n"
        f"⏱️  Modelo: {result.model} | Tempo total: {result.latency_seconds:.2f}s{tok_info}"
    )

    if show_sources:
        print("\n🔎 Trechos originais recuperados:")
        for rank, ch in enumerate(result.sources, start=1):
            warn = " [ALERTA]" if ch.has_warning else ""
            snippet = " ".join(ch.content.split())[:220]
            print(f"  {rank}. {ch.citation} {ch.chunk_id} — {ch.section}{warn}")
            print(f"     {snippet}...")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Assistente RAG Grounded — Manual Yamaha Fazer FZ25 ABS (2025)."
    )
    parser.add_argument(
        "question",
        nargs="?",
        default="",
        help="Pergunta sobre o manual da Yamaha FZ25 ABS (2025).",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Abre modo chat interativo no terminal.",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "vector", "bm25"],
        default="hybrid",
        help="Modo de recuperação (padrão: hybrid).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Quantidade de trechos enviados ao LLM (padrão: 5).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_LLM_MODEL,
        help=f"Modelo Gemini para geração (padrão: {DEFAULT_LLM_MODEL}).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Temperatura de geração (padrão: {DEFAULT_TEMPERATURE}).",
    )
    parser.add_argument(
        "--show-sources",
        action="store_true",
        help="Exibe os trechos originais recuperados abaixo da resposta.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rag = RAGGenerator(model=args.model, temperature=args.temperature)

    if args.interactive:
        print("=== Assistente RAG — Manual Yamaha Fazer FZ25 ABS (2025) ===")
        print("Digite sua pergunta (ou 'sair' para encerrar).\n")
        while True:
            try:
                question = input("Você: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nEncerrando.")
                break
            if not question:
                continue
            if question.lower() in {"sair", "exit", "quit"}:
                print("Encerrando.")
                break
            result = rag.ask(question=question, top_k=args.top_k, mode=args.mode)
            print_answer(result, show_sources=args.show_sources)
            print()
        return

    if not args.question:
        test_questions = [
            "Qual a calibragem recomendada dos pneus da FZ25 com piloto e garupa?",
            "Qual o preço médio do kit relação original da FZ25 em Manaus?",
        ]
        for q in test_questions:
            result = rag.ask(question=q, top_k=args.top_k, mode=args.mode)
            print_answer(result, show_sources=args.show_sources)
        return

    result = rag.ask(question=args.question, top_k=args.top_k, mode=args.mode)
    print_answer(result, show_sources=args.show_sources)


if __name__ == "__main__":
    main()
