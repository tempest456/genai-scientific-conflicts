import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Literal

import faiss
import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
INPUTS_FILE = ROOT / "inputs" / "abstracts.json"
INDEX_ROOT = ROOT / "assignment2" / "index"
OUT_ROOT = ROOT / "assignment2" / "outputs"

ConflictType = Literal[
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
]


class CitationItem(BaseModel):
    chunk_id: str = Field(
        description="Retrieved passage ID, e.g., A1, A3, B2."
    )
    paper: Literal["A", "B"] = Field(
        description="Whether the cited passage comes from Paper A or Paper B."
    )
    citation_tag: str = Field(
        description="Exact bracketed citation used in the explanation, e.g., [Paper B, DATA, pp. 3-6]."
    )
    supporting_quote: str = Field(
        description="Short verbatim excerpt copied from that retrieved passage."
    )
    claim_supported: str = Field(
        description="Brief summary of the statement in the explanation supported by this passage."
    )


class RagConflictOutput(BaseModel):
    conflicting_claim: str = Field(
        description="The main scientific claim on which Paper A and Paper B disagree."
    )
    conflict_type: ConflictType = Field(
        description="One of the six allowed conflict categories."
    )
    explanation: str = Field(
        description=(
            "Three to five sentences explaining the disagreement. "
            "Every factual statement must include inline citation tag(s) like [Paper A, <section>, <pages>]."
        )
    )
    used_chunks: list[CitationItem] = Field(
        description="Evidence entries mapping each inline citation tag to a retrieved chunk and verbatim quote."
    )


CATEGORY_DEFINITIONS = """Allowed conflict_type values:
- contradictory_results: The studies report opposing findings or mechanisms for the same question.
- methodological_disagreement: Differences in methods, measurements, data processing, or experimental setups lead to different conclusions.
- replication_failure: A later study attempts to reproduce an earlier result using the original data/setup and fails to confirm it.
- definition_scope_mismatch: Apparent disagreement stems from different definitions, populations, or conditions.
- effect_size_disagreement: Both studies find an effect in the same direction but estimate very different magnitudes.
- outdated_information: An earlier claim is overturned by newer data or updated evidence."""


def load_env_key() -> None:
    env_file = ROOT / ".env"
    if not os.getenv("GEMINI_API_KEY") and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("GEMINI_API_KEY="):
                os.environ["GEMINI_API_KEY"] = (
                    line.split("=", 1)[1].strip().strip('"').strip("'")
                )


def call_with_retry(fn, max_attempts: int = 6):
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as err:
            msg = str(err)
            is_rate_limit = "429" in msg or "RESOURCE_EXHAUSTED" in msg
            is_transient = any(
                tok in msg
                for tok in ("503", "UNAVAILABLE", "500", "INTERNAL", "504", "DEADLINE_EXCEEDED")
            )
            if (not is_rate_limit and not is_transient) or attempt == max_attempts - 1:
                raise
            if is_rate_limit:
                match = re.search(r"retry in\s+([\d.]+)s", msg, re.IGNORECASE)
                wait_s = max(float(match.group(1)) + 5.0, 15.0) if match else 65.0
                label = "Rate limit (429)"
            else:
                wait_s = min(10.0 * (attempt + 1), 45.0)
                label = "Server busy (503/transient)"
            print(f"  {label}. Waiting {wait_s:.0f}s before retrying (attempt {attempt + 2}/{max_attempts})...")
            time.sleep(wait_s)

def embed_query(client: genai.Client, query_text: str, embed_model: str) -> np.ndarray:
    resp = call_with_retry(
        lambda: client.models.embed_content(
            model=embed_model,
            contents=query_text,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
    )
    vec = np.array([resp.embeddings[0].values], dtype="float32")
    faiss.normalize_L2(vec)
    return vec


def build_queries(pair: dict, query_mode: str) -> tuple[str, str]:
    if query_mode == "separate":
        q_a = (
            f"Paper: {pair['paper_a_title']}. "
            f"Core claim, dataset, experimental setup, quantitative results, tables, and conclusions. "
            f"Abstract: {pair['paper_a_text']}"
        )
        q_b = (
            f"Paper: {pair['paper_b_title']}. "
            f"Replication, critique, revised measurements, methods, quantitative results, tables, and conclusions "
            f"challenging '{pair['paper_a_title']}'. "
            f"Abstract: {pair['paper_b_text']}"
        )
        return q_a, q_b

    # Baseline joint query derived strictly from titles and abstracts
    joint = (
        f"Compare the scientific disagreement, methods, datasets, measurements, and quantitative results "
        f"between '{pair['paper_a_title']}' and '{pair['paper_b_title']}'.\n"
        f"Paper A abstract: {pair['paper_a_text']}\n"
        f"Paper B abstract: {pair['paper_b_text']}"
    )
    return joint, joint


def retrieve_for_paper(
    index: faiss.Index,
    chunks: list[dict],
    query_vec: np.ndarray,
    pair_id: str,
    paper_label: str,
    top_k: int,
) -> list[dict]:
    scores, indices = index.search(query_vec, len(chunks))
    selected: list[dict] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        chunk = chunks[int(idx)]
        if chunk["pair_id"] != pair_id or chunk["paper"] != paper_label:
            continue
        rank = len(selected) + 1
        page_label = (
            f"p. {chunk['page_start']}"
            if chunk["page_start"] == chunk["page_end"]
            else f"pp. {chunk['page_start']}-{chunk['page_end']}"
        )
        selected.append(
            {
                "chunk_id": f"{paper_label}{rank}",
                "global_index": int(idx),
                "score": round(float(score), 4),
                "paper": paper_label,
                "section": chunk["section"],
                "page_start": chunk["page_start"],
                "page_end": chunk["page_end"],
                "page_label": page_label,
                "elements": chunk.get("elements", []),
                "text": chunk["text"],
            }
        )
        if len(selected) >= top_k:
            break
    return selected


def format_passages(passages: list[dict]) -> str:
    blocks = []
    for p in passages:
        mentions = (
            f" | Mentions: {', '.join(p['elements'])}" if p["elements"] else ""
        )
        header = (
            f"[Paper {p['paper']} | Chunk {p['chunk_id']} | "
            f"Section: {p['section']} | {p['page_label']}{mentions}]"
        )
        blocks.append(f"{header}\n{p['text']}")
    return "\n\n".join(blocks)


def build_rag_prompt(
    pair: dict,
    passages_a: list[dict],
    passages_b: list[dict],
) -> str:
    return f"""Analyze the scientific disagreement between Paper A and Paper B using a structured evidence comparison before producing the final JSON output:
1. Extract Paper A's central claim, empirical method/data, and headline quantitative result from the retrieved passages.
2. Extract Paper B's counter-claim, empirical method/data, and headline quantitative result from the retrieved passages.
3. Determine whether Paper B directly re-runs Paper A's original dataset/code (replication_failure), changes a measurement parameter or experimental setup (methodological_disagreement), or refutes the underlying mechanism/finding altogether (contradictory_results).
4. Write a concise, evidence-grounded explanation in 3 to 5 sentences where EVERY factual statement carries an inline citation tag.

Strict grounding and citation rules:
- Use ONLY the retrieved passages below. Do NOT rely on outside knowledge or invent numbers, tables, or section names that are not present in the retrieved text.
- Cite every factual statement inline using the paper, section (or a Table/Figure only if explicitly mentioned in that passage), and page label from the chunk header, e.g., [Paper A, III. Debt, Growth, and Inflation, pp. 10-14] or [Paper B, Table 1, p. 4].
- Copy every citation used in `explanation` into `used_chunks` with its `chunk_id` (e.g., A1, B2) and a short verbatim `supporting_quote` taken directly from that chunk.
- If key evidence is missing from the retrieved passages, state that explicitly rather than filling it in from memory.

{CATEGORY_DEFINITIONS}

Paper A Title: {pair['paper_a_title']}
Retrieved Passages from Paper A:
{format_passages(passages_a)}

Paper B Title: {pair['paper_b_title']}
Retrieved Passages from Paper B:
{format_passages(passages_b)}"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run RAG retrieval and cited conflict detection on all 3 paper pairs."
    )
    parser.add_argument(
        "--mode",
        choices=["fixed", "section"],
        default="fixed",
        help="Which FAISS index directory to load (default: fixed).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of retrieved passages per paper (default: 5).",
    )
    parser.add_argument(
        "--query-mode",
        choices=["joint", "separate"],
        default="joint",
        help="Use one joint query or separate queries for Paper A and Paper B.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        help="Gemini generation model (default: gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Subfolder name under assignment2/outputs/ (default: <mode>_k<top-k>_<query-mode>).",
    )
    args = parser.parse_args()

    load_env_key()
    if not os.getenv("GEMINI_API_KEY"):
        raise EnvironmentError("GEMINI_API_KEY is not set in environment or .env.")

    index_dir = INDEX_ROOT / args.mode
    meta = json.loads((index_dir / "metadata.json").read_text(encoding="utf-8"))
    index = faiss.read_index(str(index_dir / "chunks.index"))
    chunks = meta["chunks"]
    embed_model = meta["embed_model"]

    run_name = args.run_name or f"{args.mode}_k{args.top_k}_{args.query_mode}"
    out_dir = OUT_ROOT / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = json.loads(INPUTS_FILE.read_text(encoding="utf-8"))
    client = genai.Client()

    print(
        f"Running RAG | run={run_name} | index={args.mode} | top_k={args.top_k}/paper "
        f"| query_mode={args.query_mode} | gen_model={args.model} | embed_model={embed_model}\n"
    )

    all_results = []
    for pair in pairs:
        pair_id = pair["pair_id"]
        q_a, q_b = build_queries(pair, args.query_mode)

        vec_a = embed_query(client, q_a, embed_model)
        vec_b = vec_a if args.query_mode == "joint" else embed_query(client, q_b, embed_model)

        passages_a = retrieve_for_paper(index, chunks, vec_a, pair_id, "A", args.top_k)
        passages_b = retrieve_for_paper(index, chunks, vec_b, pair_id, "B", args.top_k)

        prompt = build_rag_prompt(pair, passages_a, passages_b)
        response = call_with_retry(
            lambda: client.models.generate_content(
                model=args.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=RagConflictOutput,
                    temperature=0.2,
                ),
            )
        )
        prediction = (
            response.parsed.model_dump()
            if response.parsed is not None
            else json.loads(response.text)
        )

        record = {
            "pair_id": pair_id,
            "run_name": run_name,
            "index_mode": args.mode,
            "chunk_size": meta["chunk_size"],
            "overlap": meta["overlap"],
            "top_k_per_paper": args.top_k,
            "query_mode": args.query_mode,
            "embed_model": embed_model,
            "gen_model": args.model,
            "queries": {"paper_a": q_a, "paper_b": q_b},
            "retrieved_paper_a": passages_a,
            "retrieved_paper_b": passages_b,
            "prediction": prediction,
        }
        (out_dir / f"{pair_id}.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8"
        )
        all_results.append(record)

        print(f"=== {pair_id} -> {prediction['conflict_type']} ===")
        print("Retrieved Paper A:")
        for p in passages_a:
            el = f" | {p['elements']}" if p["elements"] else ""
            print(f"  {p['chunk_id']} ({p['score']:.4f}) [{p['section']}, {p['page_label']}{el}]")
        print("Retrieved Paper B:")
        for p in passages_b:
            el = f" | {p['elements']}" if p["elements"] else ""
            print(f"  {p['chunk_id']} ({p['score']:.4f}) [{p['section']}, {p['page_label']}{el}]")
        print(f"Claim: {prediction['conflicting_claim']}")
        print(f"Explanation: {prediction['explanation']}")
        print(f"Cited chunks ({len(prediction['used_chunks'])}): "
              + ", ".join(c["chunk_id"] for c in prediction["used_chunks"]))
        print()
        time.sleep(2.0)

    (out_dir / "all_rag_results.json").write_text(
        json.dumps(all_results, indent=2), encoding="utf-8"
    )
    print(f"Saved RAG results to {out_dir}")


if __name__ == "__main__":
    main()