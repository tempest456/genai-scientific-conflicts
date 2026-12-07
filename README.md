# Assignment 1: Detecting Scientific Conflicts with Prompting

Course: **Engineering with Generative AI (Winter Semester 2026/27)**  
Author: **Sandesh Dahal**

## Repository Structure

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