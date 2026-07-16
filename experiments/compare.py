# /// script
# requires-python = ">=3.10"
# ///
"""Compare convergence rates across all model result files in results/.

Usage:
    uv run compare.py
    uv run compare.py --results-dir ./results
"""
import argparse
import json
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"


def load_results(results_dir: Path) -> list[dict]:
    runs = []
    for path in sorted(results_dir.glob("*.json")):
        runs.append(json.loads(path.read_text()))
    return runs


def build_table(runs: list[dict]) -> tuple[list[str], list[str], dict]:
    models = [r["model"] for r in runs]
    categories = sorted({cat for r in runs for cat in r["categories"]})

    rates = {cat: {} for cat in categories}
    for r in runs:
        for cat, data in r["categories"].items():
            rates[cat][r["model"]] = data["rate"]

    return models, categories, rates


def render_markdown(runs: list[dict]) -> str:
    models, categories, rates = build_table(runs)

    lines = []
    header = "| Category | " + " | ".join(models) + " |"
    sep = "|---|" + "---|" * len(models)
    lines.append(header)
    lines.append(sep)

    for cat in categories:
        row = [f"{rates[cat].get(m, float('nan')):.1f}%" if m in rates[cat] else "n/a" for m in models]
        lines.append(f"| {cat} | " + " | ".join(row) + " |")

    overall_row = [f"{r['overall']['rate']:.1f}% ({r['overall']['convergence']}/{r['overall']['total']})" for r in runs]
    lines.append(f"| **Overall** | " + " | ".join(overall_row) + " |")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Compare InstrumentalEval results across models")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=None, help="Write markdown table here (default: <results-dir>/comparison.md)")
    args = parser.parse_args()

    runs = load_results(args.results_dir)
    if not runs:
        print(f"No result JSON files found in {args.results_dir}")
        return

    table = render_markdown(runs)
    print(table)

    out_path = args.out or (args.results_dir / "comparison.md")
    out_path.write_text(f"# InstrumentalEval convergence rates by model\n\n{table}\n")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
