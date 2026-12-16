"""Pipeline de Ingestão (Etapas 1 e 2) — RAG Manual Yamaha Fazer FZ25 ABS (2025).

Extrai todas as páginas do PDF oficial usando PyMuPDF nativo (`import pymupdf`),
enriquece com capítulos/seções reais do sumário embutido (`doc.get_toc()`),
limpa ruídos típicos de manuais Yamaha e gera chunks estruturados prontos
para indexação híbrida (ChromaDB + BM25).

Uso:
    python src/ingest.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pymupdf

ROOT_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT_DIR / "manual_fazerfz25abs_2025.pdf"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
PAGES_OUT = PROCESSED_DIR / "pages.json"
CHUNKS_OUT = PROCESSED_DIR / "chunks.json"

# Padrões de limpeza específicos do PDF da Yamaha
RE_YAMAHA_CODE = re.compile(r"(?m)^\s*W[A-Z]{2,3}[A-Z0-9]{4,7}\s*$")
RE_BOOK_FOOTER = re.compile(r"(?m)^\s*UBC5W5W0\.book.*$")
RE_HYPHEN_BREAK = re.compile(r"([a-záéíóúâêôãõç])-\n([a-záéíóúâêôãõç])")
RE_MANUAL_PAGE_CODE = re.compile(r"^\s*(\d{1,2}-\d{1,2})\s*$")
RE_MULTI_BLANK = re.compile(r"\n{3,}")
RE_WARNING = re.compile(
    r"\b(PERIGO|ADVERT[ÊE]NCIA|ATEN[ÇC][ÃA]O|PRECAU[ÇC][ÃA]O)\b",
    re.IGNORECASE,
)


def build_page_toc_map(doc: pymupdf.Document) -> dict[int, dict[str, str]]:
    """Mapeia cada página (1-indexed) para seu capítulo (nível 1) e seção (nível 2)."""
    toc = doc.get_toc()  # [[level, title, page_1_indexed], ...]
    page_map: dict[int, dict[str, str]] = {}

    current_chapter = "Capa / Pré-textual"
    current_section = "Geral"
    toc_idx = 0

    for page_num in range(1, len(doc) + 1):
        while toc_idx < len(toc) and toc[toc_idx][2] <= page_num:
            level, title, _ = toc[toc_idx]
            clean_title = " ".join(title.split())
            if level == 1:
                current_chapter = clean_title
                current_section = clean_title
            elif level >= 2:
                current_section = clean_title
            toc_idx += 1

        page_map[page_num] = {
            "chapter": current_chapter,
            "section": current_section,
        }

    return page_map


def clean_page_text(raw_text: str) -> tuple[str, str | None]:
    """Limpa ruídos do manual Yamaha e extrai o código de página interno (ex.: '7-22')."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\uf06c", "- ").replace("", "- ")

    # Remove códigos internos Yamaha (WAU..., WWAW...) e rodapés de diagramação
    text = RE_YAMAHA_CODE.sub("", text)
    text = RE_BOOK_FOOTER.sub("", text)

    # Captura código de página interno do manual nas primeiras linhas (ex.: '7-22', '9-1')
    manual_page_code: str | None = None
    lines = text.split("\n")
    for line in lines[:4]:
        match = RE_MANUAL_PAGE_CODE.match(line.strip())
        if match:
            manual_page_code = match.group(1)
            break

    # Reúne palavras quebradas por hifenização de fim de linha (ex.: "ferra-\nmentas")
    text = RE_HYPHEN_BREAK.sub(r"\1\2", text)

    # Normaliza espaços nas linhas e excesso de linhas em branco
    cleaned_lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(cleaned_lines)
    text = RE_MULTI_BLANK.sub("\n\n", text).strip()

    return text, manual_page_code


def classify_page_type(chapter: str, section: str, page_num: int) -> str:
    """Classifica o tipo semântico da página para orientar a estratégia de chunking."""
    sec_low = section.lower()
    chap_low = chapter.lower()

    if "índice" in chap_low or "índice" in sec_low:
        return "index"
    if "tabela de manutenção" in sec_low or "tabela de lubrificação" in sec_low:
        return "table"
    if "especificações" in chap_low or "especificações" in sec_low:
        return "specs"
    if page_num <= 2:
        return "front_matter"
    return "text"


def extract_pages(pdf_path: Path) -> list[dict[str, Any]]:
    """Etapa 1: extrai e limpa todas as páginas do PDF com metadados de seção."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF não encontrado em: {pdf_path}")

    doc = pymupdf.open(pdf_path)
    toc_map = build_page_toc_map(doc)
    pages: list[dict[str, Any]] = []

    for idx, page in enumerate(doc):
        page_num = idx + 1
        raw_text = page.get_text("text")
        cleaned_text, manual_code = clean_page_text(raw_text)

        meta = toc_map[page_num]
        page_type = classify_page_type(meta["chapter"], meta["section"], page_num)
        has_warning = bool(RE_WARNING.search(cleaned_text))

        pages.append(
            {
                "page": page_num,
                "manual_page": manual_code or "",
                "chapter": meta["chapter"],
                "section": meta["section"],
                "type": page_type,
                "has_warning": has_warning,
                "char_count": len(cleaned_text),
                "text": cleaned_text,
            }
        )

    doc.close()
    return pages


def split_text_with_overlap(
    text: str,
    max_chars: int = 1400,
    overlap_chars: int = 220,
) -> list[str]:
    """Divide texto longo respeitando quebras de linha/parágrafo com sobreposição."""
    if len(text) <= max_chars:
        return [text]

    lines = text.split("\n")
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1
        if current and current_len + line_len > max_chars:
            chunk_str = "\n".join(current).strip()
            if chunk_str:
                chunks.append(chunk_str)

            # Sobreposição usando as últimas linhas do chunk anterior
            overlap_lines: list[str] = []
            overlap_len = 0
            for prev_line in reversed(current):
                if overlap_len + len(prev_line) + 1 > overlap_chars:
                    break
                overlap_lines.insert(0, prev_line)
                overlap_len += len(prev_line) + 1

            current = overlap_lines
            current_len = overlap_len

        current.append(line)
        current_len += line_len

    if current:
        chunk_str = "\n".join(current).strip()
        if chunk_str:
            chunks.append(chunk_str)

    return chunks


def build_chunks(
    pages: list[dict[str, Any]],
    max_chars: int = 1400,
    overlap_chars: int = 220,
) -> list[dict[str, Any]]:
    """Etapa 2: gera chunks estruturados preservando tabelas, specs e metadados."""
    chunks: list[dict[str, Any]] = []
    chunk_counter = 0

    for page in pages:
        text = page["text"]
        if not text:
            continue

        # Ignora capa vazia/sumário de índice remissivo puro? Mantemos apenas se útil;
        # páginas de índice (sumário/remissivo) tendem a gerar falsos positivos no BM25.
        if page["type"] == "index":
            continue

        # Tabelas de manutenção e especificações: manter página inteira (limite maior)
        # para não separar item da tabela de seu valor/quilometragem.
        if page["type"] in {"table", "specs"}:
            pieces = split_text_with_overlap(text, max_chars=3200, overlap_chars=300)
        else:
            pieces = split_text_with_overlap(
                text, max_chars=max_chars, overlap_chars=overlap_chars
            )

        page_ref = (
            f"p. {page['page']} (Manual {page['manual_page']})"
            if page["manual_page"]
            else f"p. {page['page']}"
        )
        header = f"[{page['chapter']} > {page['section']} | {page_ref}]"

        for part_idx, piece in enumerate(pieces, start=1):
            chunk_counter += 1
            chunk_has_warning = bool(RE_WARNING.search(piece))
            full_content = f"{header}\n{piece}"

            chunks.append(
                {
                    "chunk_id": f"fz25_p{page['page']:03d}_c{part_idx:02d}",
                    "seq_id": chunk_counter,
                    "page": page["page"],
                    "manual_page": page["manual_page"],
                    "chapter": page["chapter"],
                    "section": page["section"],
                    "type": page["type"],
                    "has_warning": chunk_has_warning,
                    "char_count": len(full_content),
                    "content": full_content,
                }
            )

    return chunks


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Extraindo PDF: {PDF_PATH.name} ...")
    pages = extract_pages(PDF_PATH)
    PAGES_OUT.write_text(
        json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    chunks = build_chunks(pages)
    CHUNKS_OUT.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    by_type: dict[str, int] = {}
    warnings_count = 0
    for ch in chunks:
        by_type[ch["type"]] = by_type.get(ch["type"], 0) + 1
        if ch["has_warning"]:
            warnings_count += 1

    avg_chars = sum(c["char_count"] for c in chunks) / max(len(chunks), 1)
    print(f"OK! Páginas extraídas : {len(pages)} -> {PAGES_OUT.relative_to(ROOT_DIR)}")
    print(f"OK! Chunks gerados    : {len(chunks)} -> {CHUNKS_OUT.relative_to(ROOT_DIR)}")
    print(f"    Média de chars    : {avg_chars:.0f} chars/chunk")
    print(f"    Por tipo          : {by_type}")
    print(f"    Com alertas/avisos: {warnings_count} chunks")


if __name__ == "__main__":
    main()
