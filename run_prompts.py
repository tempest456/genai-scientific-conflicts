import argparse
import json
import os
import time
from pathlib import Path
from typing import Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

ConflictType = Literal[
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
]


class ConflictOutput(BaseModel):
    conflicting_claim: str = Field(
        description="The main scientific claim on which Paper A and Paper B disagree."
    )
    conflict_type: ConflictType = Field(
        description="One of the six allowed conflict categories."
    )
    explanation: str = Field(
        description="Two to four sentences explaining the disagreement between Paper A and Paper B."
    )


CATEGORY_DEFINITIONS = """Allowed conflict_type values:
- contradictory_results: The studies report opposing findings or mechanisms for the same question.
- methodological_disagreement: Differences in methods, measurements, data processing, or experimental setups lead to different conclusions.
- replication_failure: A later study attempts to reproduce an earlier result using the original data/setup and fails to confirm it.
- definition_scope_mismatch: Apparent disagreement stems from different definitions, populations, or conditions.
- effect_size_disagreement: Both studies find an effect in the same direction but estimate very different magnitudes.
- outdated_information: An earlier claim is overturned by newer data or updated evidence."""


def build_zero_shot_prompt(pair: dict) -> str:
    return f"""Identify the scientific disagreement between Paper A and Paper B based solely on the texts below.

{CATEGORY_DEFINITIONS}

Paper A ({pair['paper_a_title']}):
{pair['paper_a_text']}

Paper B ({pair['paper_b_title']}):
{pair['paper_b_text']}

Return a JSON object with:
- conflicting_claim: the main claim on which the papers disagree
- conflict_type: one of the allowed categories above
- explanation: two to four sentences explaining the disagreement"""


def build_few_shot_prompt(pair: dict) -> str:
    return f"""You are a scientific literature analyst classifying disagreements between pairs of research papers.

{CATEGORY_DEFINITIONS}

Example:
Paper A (Effect of High-Dose Vitamin D on Bone Density):
We conducted a 2-year randomized trial of 400 adults taking 4,000 IU/day of vitamin D and observed a 3.2% increase in lumbar spine bone mineral density compared to placebo.

Paper B (Re-evaluating High-Dose Vitamin D Supplementation):
Using high-resolution peripheral quantitative CT instead of dual-energy X-ray absorptiometry (DXA), we found that 4,000 IU/day of vitamin D over 2 years yielded no statistically significant gain in radial or tibial bone density.

Example JSON Output:
{{
  "conflicting_claim": "Daily supplementation with 4,000 IU of vitamin D increases bone mineral density over two years.",
  "conflict_type": "methodological_disagreement",
  "explanation": "Paper A reports a 3.2% bone density gain using DXA imaging, whereas Paper B finds no significant improvement when measuring bone density with high-resolution CT. The conflict arises from differing imaging measurement techniques rather than identical protocols."
}}

Now analyze the following target pair:

Paper A ({pair['paper_a_title']}):
{pair['paper_a_text']}

Paper B ({pair['paper_b_title']}):
{pair['paper_b_text']}"""


def build_structured_evidence_prompt(pair: dict) -> str:
    return f"""Analyze the scientific disagreement between Paper A and Paper B using a structured comparison before producing the final JSON output:
1. Extract Paper A's central claim, empirical method/data, and headline quantitative result.
2. Extract Paper B's counter-claim, empirical method/data, and headline quantitative result.
3. Determine whether Paper B directly re-runs Paper A's original dataset/code (replication_failure), changes a measurement parameter or experimental setup (methodological_disagreement), or refutes the underlying mechanism/finding altogether (contradictory_results).
4. Write a concise, evidence-grounded explanation in 2 to 4 sentences.

{CATEGORY_DEFINITIONS}

Paper A ({pair['paper_a_title']}):
{pair['paper_a_text']}

Paper B ({pair['paper_b_title']}):
{pair['paper_b_text']}"""


STRATEGIES = {
    "strategy_1_zero_shot": build_zero_shot_prompt,
    "strategy_2_few_shot": build_few_shot_prompt,
    "strategy_3_structured_evidence": build_structured_evidence_prompt,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run prompting strategies on paper pairs.")
    parser.add_argument(
        "--model",
        default=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        help="Gemini model name (default: gemini-3.5-flash-lite)",
    )
    parser.add_argument(
        "--inputs",
        default="inputs/abstracts.json",
        help="Path to input abstracts JSON file",
    )
    parser.add_argument(
        "--outdir",
        default="outputs",
        help="Directory to write generated JSON predictions",
    )
    args = parser.parse_args()

    env_file = Path(".env")
    if not os.getenv("GEMINI_API_KEY") and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("GEMINI_API_KEY="):
                os.environ["GEMINI_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")


    if not os.getenv("GEMINI_API_KEY"):
        raise EnvironmentError("GEMINI_API_KEY environment variable is not set.")

    client = genai.Client()
    pairs = json.loads(Path(args.inputs).read_text(encoding="utf-8"))
    out_root = Path(args.outdir)
    out_root.mkdir(parents=True, exist_ok=True)

    summary = []
    for pair in pairs:
        pair_id = pair["pair_id"]
        for strategy_name, prompt_fn in STRATEGIES.items():
            prompt = prompt_fn(pair)
            response = client.models.generate_content(
                model=args.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ConflictOutput,
                    temperature=0.2,
                ),
            )
            result_dict = (
                response.parsed.model_dump()
                if response.parsed is not None
                else json.loads(response.text)
            )

            strategy_dir = out_root / strategy_name
            strategy_dir.mkdir(parents=True, exist_ok=True)
            out_file = strategy_dir / f"{pair_id}.json"
            out_file.write_text(json.dumps(result_dict, indent=2), encoding="utf-8")

            summary.append(
                {
                    "pair_id": pair_id,
                    "strategy": strategy_name,
                    "model": args.model,
                    "output_file": str(out_file),
                    **result_dict,
                }
            )
            print(f"[OK] {pair_id} | {strategy_name} -> {result_dict['conflict_type']}")
            time.sleep(1.0)

    (out_root / "all_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\nSaved combined results to {out_root / 'all_results.json'}")


if __name__ == "__main__":
    main()