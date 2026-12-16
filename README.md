# 🏍️ RAG — Manual Técnico Yamaha Fazer FZ25 ABS (2025)

Assistente técnico baseado em **RAG (*Retrieval-Augmented Generation*)** especializado exclusivamente no **Manual do Proprietário da Yamaha Fazer FZ25 ABS (modelo 2025, PT-BR)**, implementado em **Python puro** (sem LangChain) com busca híbrida, citações obrigatórias de página, preservação de alertas de segurança e avaliação automatizada (*RAG Evals*).

---

## ✨ Principais Recursos (`v1.0`)

* **Ingestão Estruturada (`src/ingest.py`):** extração limpa das 118 páginas via `PyMuPDF` nativo com mapeamento automático de capítulos/seções pelo sumário oficial (`doc.get_toc()`), limpeza de ruídos Yamaha, preservação de tabelas/especificações e marcação de alertas de segurança (`162 chunks`, `69` com alertas).
* **Indexação Híbrida Persistida (`src/index.py`):**
  * **Índice Vetorial:** `ChromaDB` persistido em `data/index/chroma/` com embeddings `gemini-embedding-001` (`3072` dimensões, `RETRIEVAL_DOCUMENT`, distância cosseno).
  * **Índice Lexical:** `BM25Okapi` (`rank-bm25`) persistido em `data/index/bm25.pkl` com tokenizador técnico em PT-BR (`tokenize_text`), preservando especificações como `10w-40`, `29 psi`, `7-22` e `y-connect`.
* **Recuperação Híbrida (`src/retriever.py`):** combina ChromaDB + BM25 via **RRF (*Reciprocal Rank Fusion*, `k=60`)** retornando `top-5` trechos com rastreabilidade (`vec_rank` e `bm25_rank`).
* **Geração Fundamentada (`src/generator.py`):** `gemini-3.5-flash-lite` com temperatura baixa (`0.1`) e guardrails rígidos:
  * **Zero Chute (`RN01`):** jamais estima valores técnicos ausentes do contexto.
  * **Alertas de Segurança (`RN02`):** destaca avisos de `PERIGO`, `ADVERTÊNCIA` e `ATENÇÃO`.
  * **Citações `[p. XX]` (`RF03`):** toda afirmação técnica referencia a página de origem.
  * **Abstenção Segura (`RF04`):** recusa explicitamente perguntas fora do manual.
* **Interface Web (`src/app.py`):** chat interativo em **Streamlit** com fontes auditáveis expansíveis e seleção de modo (`hybrid`, `vector`, `bm25`).
* **Avaliação Automatizada (`evals/`):** *Golden Dataset* com 25 perguntas (`20` no escopo + `5` fora de escopo) e script `evals/run_evals.py`.

---

## 📊 Resultados dos Evals (`v1.0`)

Avaliação executada com `python evals/run_evals.py --with-llm` sobre [evals/golden_dataset.json](evals/golden_dataset.json):

| Dimensão | Métrica | Resultado (`v1.0`) |
| :--- | :--- | :---: |
| **Retrieval — Vetorial (ChromaDB)** | `Recall@5` / `MRR` | `100.0%` (20/20) / `0.9750` |
| **Retrieval — Lexical (BM25)** | `Recall@5` / `MRR` | `100.0%` (20/20) / `0.8000` |
| **Retrieval — Híbrido (RRF)** | `Recall@5` / `MRR` | `100.0%` (20/20) / `0.9750` |
| **Geração — Citações Auditáveis** | `[p. XX]` dentro do contexto | `95.0%` |
| **Geração — Abstenção (Fora de Escopo)** | `Refusal Rate` | `100.0%` (5/5) |
| **Desempenho Ponta a Ponta** | Latência média / máxima | `1.76s` / `3.63s` |

---

## 📁 Estrutura do Projeto

```text
RAG_FZ25/
├── manual_fazerfz25abs_2025.pdf      # Manual oficial (118 páginas)
├── data/
│   ├── processed/                    # pages.json e chunks.json (162 chunks)
│   └── index/                        # ChromaDB (chroma/) + BM25 (bm25.pkl) [ignorado no Git]
├── src/
│   ├── ingest.py                     # Etapas 1–2: extração, limpeza e chunking
│   ├── index.py                      # Etapa 3: embeddings Gemini + ChromaDB + BM25 + --verify
│   ├── retriever.py                  # Etapa 4: busca híbrida RRF + CLI comparativa
│   ├── generator.py                  # Etapa 5: geração grounded + guardrails + CLI/chat
│   └── app.py                        # Etapa 6: interface web Streamlit
├── evals/
│   ├── golden_dataset.json           # 25 perguntas anotadas (20 in-scope + 5 OOS)
│   ├── run_evals.py                  # Benchmark de Recall@5, MRR, citações e abstenção
│   └── last_eval_report.json         # Último relatório gerado
├── notebooks/
│   └── 01_inspecao_pdf.ipynb         # Análise exploratória inicial do PDF
├── .env.example
├── requirements.txt
└── README.md
```

---

## 🚀 Como Executar

### 1. Setup do ambiente
```powershell
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

Copie `.env.example` para `.env` e preencha sua `GEMINI_API_KEY`:
```powershell
Copy-Item .env.example .env
```

### 2. Pipeline *Offline* (executar 1 vez)
```powershell
python src\ingest.py
python src\index.py
python src\index.py --verify
```

### 3. Consultar via CLI ou Interface Web
```powershell
# Busca híbrida (apenas retrieval)
python src\retriever.py "óleo do motor 10W-40" --mode compare

# Pergunta completa com LLM + fontes
python src\generator.py "Qual a calibragem recomendada dos pneus?" --show-sources

# Chat interativo no terminal
python src\generator.py --interactive --show-sources

# Interface Web (Streamlit)
streamlit run src\app.py
```

### 4. Rodar Evals
```powershell
python evals\run_evals.py             # Apenas retrieval (rápido)
python evals\run_evals.py --with-llm  # Retrieval + Geração LLM
```

---

## 🗺️ Próximos Passos (`v2`)
* Branch `feat/ollama-local`: suporte 100% offline com **Ollama** (LLM + embeddings locais) comparado no mesmo `evals/run_evals.py`.
* Refinamento de chunking para tabelas longas (ex.: tabela de pressão de pneus na p. 68).
* Integração via API REST com o projeto **MotoPlan & Garagem**.
