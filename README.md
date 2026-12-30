# Assignment 1 and 2

## Assignment 1: Detecting Scientific Conflicts with Prompting

**Course:** Engineering with Generative AI (Winter Semester 2026/27)  
**Author:** Sandesh Dahal

### Repository Structure

```text
├── pair1.json                  # Gold label: Economics (replication_failure)
├── pair2.json                  # Gold label: Astrophysics (methodological_disagreement)
├── pair3.json                  # Gold label: Computer Science (contradictory_results)
├── inputs/
│   └── abstracts.json          # Fixed Paper A & B abstracts used across all prompts
├── outputs/
│   ├── strategy_1_zero_shot/
│   ├── strategy_2_few_shot/
│   ├── strategy_3_structured_evidence/
│   └── all_results.json        # Combined model predictions
├── run_prompts.py              # Runs 3 prompting strategies via Gemini API
├── evaluate.py                 # Compares generated predictions against gold labels
├── requirements.txt            # Python dependencies
└── README.md
```

### Strategies & Results Summary

All three strategies were run with `gemini-3.5-flash-lite` (`temperature=0.2`) using Pydantic-enforced JSON outputs over identical cleaned abstracts:

| Strategy | Type Match | Pair 1 Score (1–5) | Pair 2 Score (1–5) | Pair 3 Score (1–5) |
| :--- | :---: | :---: | :---: | :---: |
| `strategy_1_zero_shot` | 1/3 | 3 | 3 | 4 |
| `strategy_2_few_shot` | 2/3 | 4 | 3 | 5 |
| `strategy_3_structured_evidence` | **3/3** | **5** | **5** | **5** |

---

## Assignment 2: Grounding Conflict Detection with RAG

Assignment 2 extends the same three paper pairs (`pair1.json`–`pair3.json`) and repository with a full-text Retrieval-Augmented Generation (RAG) pipeline and citation verification.

### RAG Setup

| Component | Configuration |
| :--- | :--- |
| **Parser** | PyMuPDF (`pymupdf`), page-by-page text extraction with regex section/page-span tracking (`References`/`Bibliography` excluded) |
| **Chunking** | Baseline `fixed` sliding window (`1200` chars, `200`-char overlap) → **314 chunks** across 6 PDFs |
| **Embedding Model** | `gemini-embedding-001` (3,072-dim, L2-normalized; `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) |
| **Vector Store** | FAISS `IndexFlatIP` (exact cosine similarity on normalized vectors) |
| **Retrieval** | Top-`k = 5` chunks per paper (**10 chunks per pair**) |
| **Generation Model** | `gemini-3.5-flash-lite` (`temperature=0.2`, Pydantic structured JSON schema adapted from Assignment 1's `strategy_3_structured_evidence`) |

### Directory Structure

- `papers/` *(gitignored)* — downloaded full PDFs named `Pair1A.pdf`–`Pair3B.pdf`:
  - `Pair1A.pdf`: Reinhart & Rogoff (2010), NBER WP 15639
  - `Pair1B.pdf`: Herndon, Ash, & Pollin (2013/2014), PERI WP 322
  - `Pair2A.pdf`: van Dokkum et al. (2018), arXiv:1803.10237
  - `Pair2B.pdf`: Trujillo et al. (2019), arXiv:1806.10141
  - `Pair3A.pdf`: Ioffe & Szegedy (2015), arXiv:1502.03167
  - `Pair3B.pdf`: Santurkar et al. (2018), arXiv:1805.11604
- `assignment2/ingest_and_index.py` — parses, chunks, embeds, and writes FAISS index + metadata to `assignment2/index/` *(gitignored)*
- `assignment2/run_rag.py` — retrieves top-`k` passages per paper and generates cited JSON predictions (supports `--query-mode joint` and `--query-mode separate`)
- `assignment2/evaluate_rag.py` — compares Assignment 2 runs against `outputs/strategy_3_structured_evidence`, auto-checks verbatim quotes, and prints source chunks for manual citation auditing
- `assignment2/outputs/fixed_k5_joint/` — baseline RAG outputs (joint abstract query)
- `assignment2/outputs/fixed_k5_separate/` — Part 3 improved RAG outputs (separate per-paper queries)

### Reproducing Assignment 2

> **Immediate inspection (no API key needed):** Saved retrieved chunks, predictions, and citations are committed under `assignment2/outputs/`. Run `evaluate_rag.py` directly without setting an API key.

1. Install the updated dependencies in your virtual environment (with `GEMINI_API_KEY` set in `.env`):
   ```bash
   pip install -r requirements.txt
   ```
2. Place the six PDFs in `papers/` using the exact names above (`Pair1A.pdf`–`Pair3B.pdf`).
3. Build the FAISS index *(takes ~3–4 minutes on the Free Tier due to a 65s pause between batches of 80 chunks to stay under the 100 requests/min embedding limit)*:
   ```bash
   python assignment2/ingest_and_index.py --mode fixed
   ```
4. Run baseline (`joint`) and Part 3 (`separate`) RAG experiments:
   ```bash
   python assignment2/run_rag.py --mode fixed --top-k 5 --query-mode joint
   python assignment2/run_rag.py --mode fixed --top-k 5 --query-mode separate
   ```
5. Run evaluation and citation inspection:
   ```bash
   python assignment2/evaluate_rag.py --run fixed_k5_joint
   python assignment2/evaluate_rag.py --run fixed_k5_separate
   ```

### Results Summary

| Run | Conflict Type Match | Verbatim Quote Present | Inline Citations Manually Verified |
| :--- | :---: | :---: | :--- |
| Assignment 1 (`strategy_3_structured_evidence`) | 3/3 | N/A | N/A |
| Assignment 2 Baseline (`fixed_k5_joint`) | 3/3 | 10/10\* | 8/11 Supported (72.7%), 3 Partially Supported, 0 Unsupported |
| Assignment 2 Improved (`fixed_k5_separate`) | 3/3 | 9/9\* | 8/9 Supported (88.9%), 1 Partially Supported, 0 Unsupported |

*\*Automated substring checks flagged Unicode ligatures (`ﬁ`/`ﬀ`), superscripts, and a page-break split as `NEAR_MATCH`; all quotes were manually confirmed in their source chunks.*