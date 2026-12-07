import json
from pathlib import Path

GOLD_FILES = ["pair1.json", "pair2.json", "pair3.json"]
STRATEGIES = [
    "strategy_1_zero_shot",
    "strategy_2_few_shot",
    "strategy_3_structured_evidence",
]


def main() -> None:
    gold_by_id = {}
    for gf in GOLD_FILES:
        data = json.loads(Path(gf).read_text(encoding="utf-8"))
        gold_by_id[data["pair_id"]] = data

    print("| Pair ID | Strategy | Gold Type | Predicted Type | Type Match | Manual Score (1-5) |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- |")

    for pair_id, gold in gold_by_id.items():
        for strategy in STRATEGIES:
            pred_path = Path("outputs") / strategy / f"{pair_id}.json"
            if not pred_path.exists():
                continue
            pred = json.loads(pred_path.read_text(encoding="utf-8"))
            match = "Yes" if pred["conflict_type"] == gold["conflict_type"] else "No"
            print(
                f"| `{pair_id}` | `{strategy}` | `{gold['conflict_type']}` "
                f"| `{pred['conflict_type']}` | {match} | _TODO_ |"
            )

    print("\n--- Detailed Side-by-Side Comparison for Manual Scoring ---")
    for pair_id, gold in gold_by_id.items():
        print(f"\n=== {pair_id} ({gold['domain']}) ===")
        print(f"GOLD TYPE : {gold['conflict_type']}")
        print(f"GOLD CLAIM: {gold['conflicting_claim']}")
        print(f"GOLD EXPL : {gold['explanation']}")
        for strategy in STRATEGIES:
            pred_path = Path("outputs") / strategy / f"{pair_id}.json"
            if not pred_path.exists():
                continue
            pred = json.loads(pred_path.read_text(encoding="utf-8"))
            print(f"\n  [{strategy}]")
            print(f"  PRED TYPE : {pred['conflict_type']}")
            print(f"  PRED CLAIM: {pred['conflicting_claim']}")
            print(f"  PRED EXPL : {pred['explanation']}")


if __name__ == "__main__":
    main()