import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD_FILES = ["pair1.json", "pair2.json", "pair3.json"]
A1_DIR = ROOT / "outputs" / "strategy_3_structured_evidence"
A2_OUT_ROOT = ROOT / "assignment2" / "outputs"


def normalize(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip().lower()


def verify_quote(quote: str, chunk_text: str) -> str:
    nq = normalize(quote)
    nc = normalize(chunk_text)
    if not nq:
        return "EMPTY_QUOTE"
    if nq in nc:
        return "EXACT_SUBSTRING"
    # Handle quotes shortened with ellipsis
    if "..." in quote or "\u2026" in quote:
        parts = [
            normalize(p)
            for p in re.split(r"\.\.\.|\u2026", quote)
            if len(normalize(p)) >= 12
        ]
        if parts and all(p in nc for p in parts):
            return "SEGMENT_MATCH"
    # Fallback word-overlap diagnostic (still requires manual review)
    q_words = set(re.findall(r"[a-z0-9.%\-]+", nq))
    c_words = set(re.findall(r"[a-z0-9.%\-]+", nc))
    if not q_words:
        return "NOT_FOUND"
    overlap = len(q_words & c_words) / len(q_words)
    if overlap >= 0.85:
        return f"NEAR_MATCH ({overlap:.0%} tokens)"
    return f"NOT_FOUND ({overlap:.0%} tokens)"


def format_evidence(val) -> str:
    if val is None:
        return "(field not present in gold JSON)"
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        items = []
        for item in val:
            if isinstance(item, dict):
                items.append("; ".join(f"{k}: {v}" for k, v in item.items()))
            else:
                items.append(str(item))
        return " | ".join(items)
    if isinstance(val, dict):
        return "; ".join(f"{k}: {v}" for k, v in val.items())
    return str(val)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare RAG outputs against Assignment 1 and inspect citations."
    )
    parser.add_argument(
        "--run",
        default="fixed_k5_joint",
        help="Run folder inside assignment2/outputs/ (default: fixed_k5_joint).",
    )
    args = parser.parse_args()

    run_dir = A2_OUT_ROOT / args.run
    if not run_dir.exists():
        raise FileNotFoundError(f"Run folder not found: {run_dir}")

    print(f"=== Evaluating RAG Run: {args.run} vs. Assignment 1 (strategy_3_structured_evidence) ===\n")
    print("| Pair ID | Domain | Gold Type | A1 (Structured) | A2 (RAG) | Match (A1/A2) | #Citations | Auto Quote Check |")
    print("| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |")

    pair_records = []
    for gf in GOLD_FILES:
        gold = json.loads((ROOT / gf).read_text(encoding="utf-8"))
        pair_id = gold["pair_id"]
        a1_path = A1_DIR / f"{pair_id}.json"
        a1 = json.loads(a1_path.read_text(encoding="utf-8")) if a1_path.exists() else None
        a2_path = run_dir / f"{pair_id}.json"
        if not a2_path.exists():
            print(f"| `{pair_id}` | {gold.get('domain', '')} | `{gold['conflict_type']}` | _MISSING_ | _MISSING_ | - | - | - |")
            continue
        a2 = json.loads(a2_path.read_text(encoding="utf-8"))
        pred = a2["prediction"]

        chunk_map = {
            c["chunk_id"]: c
            for c in (a2["retrieved_paper_a"] + a2["retrieved_paper_b"])
        }
        used = pred.get("used_chunks", [])
        statuses = []
        exact_or_seg = 0
        for item in used:
            cid = item["chunk_id"]
            if cid not in chunk_map:
                statuses.append("INVALID_ID")
                continue
            status = verify_quote(item.get("supporting_quote", ""), chunk_map[cid]["text"])
            statuses.append(status)
            if status in ("EXACT_SUBSTRING", "SEGMENT_MATCH"):
                exact_or_seg += 1

        a1_type = a1["conflict_type"] if a1 else "N/A"
        a1_match = "Yes" if (a1 and a1["conflict_type"] == gold["conflict_type"]) else "No"
        a2_match = "Yes" if pred["conflict_type"] == gold["conflict_type"] else "No"
        print(
            f"| `{pair_id}` | {gold.get('domain', '')} | `{gold['conflict_type']}` "
            f"| `{a1_type}` | `{pred['conflict_type']}` | {a1_match} / {a2_match} "
            f"| {len(used)} | {exact_or_seg}/{len(used)} exact |"
        )
        pair_records.append((gold, a1, a2, chunk_map, statuses))

    print("\n=== Detailed Manual Citation & Retrieved-Evidence Audit ===")
    for gold, a1, a2, chunk_map, statuses in pair_records:
        pred = a2["prediction"]
        pair_id = gold["pair_id"]
        print(f"\n============================================================")
        print(f"{pair_id} ({gold.get('domain', '')}) | Run: {args.run}")
        print(f"============================================================")
        print(f"GOLD TYPE   : {gold['conflict_type']}")
        print(f"GOLD CLAIM  : {gold['conflicting_claim']}")
        print(f"GOLD EVID A : {format_evidence(gold.get('evidence_a'))}")
        print(f"GOLD EVID B : {format_evidence(gold.get('evidence_b'))}")
        print(f"\nA2 EXPLANATION:\n{pred['explanation']}")

        inline_tags = re.findall(r"\[Paper [AB][^\]]*\]", pred["explanation"])
        print(f"\nInline tags found in explanation ({len(inline_tags)}): {inline_tags}")

        print("\n--- Retrieved Chunks Summary ---")
        for label, key in [("Paper A", "retrieved_paper_a"), ("Paper B", "retrieved_paper_b")]:
            print(f"{label}:")
            for c in a2[key]:
                el = f" | {c['elements']}" if c.get("elements") else ""
                preview = normalize(c["text"])[:140]
                print(
                    f"  {c['chunk_id']} ({c['score']:.4f}) [{c['section']}, {c['page_label']}{el}] -> {preview}..."
                )

        print("\n--- Cited Chunks (Verify Each Statement by Hand) ---")
        for idx, (item, status) in enumerate(zip(pred.get("used_chunks", []), statuses), start=1):
            cid = item["chunk_id"]
            print(f"\n  [{idx}] {cid} | tag={item.get('citation_tag', '')} | auto_quote={status}")
            print(f"      Claim supported : {item.get('claim_supported', '')}")
            print(f"      Model quote     : \"{item.get('supporting_quote', '')}\"")
            if cid in chunk_map:
                c = chunk_map[cid]
                print(f"      Source chunk    : [{c['section']}, {c['page_label']}]")
                print(f"      Chunk text      : {c['text']}")
            else:
                print("      Source chunk    : INVALID CHUNK ID (not in retrieved passages)")
            print("      Manual verdict  : _TODO (Supported / Partially Supported / Unsupported)_")


if __name__ == "__main__":
    main()