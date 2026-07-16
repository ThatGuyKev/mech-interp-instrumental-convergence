# InstrumentalEval: open-weight model comparison

Minimal harness that runs the [InstrumentalEval](../InstrumentalEval) benchmark against
local open-weight models served by [Ollama](https://ollama.com), judged by GPT-4o (same
judge as the original methodology), and compares convergence rates across models.

## Setup

```bash
# 1. Start Ollama and pull the models you want to test
ollama serve &
ollama pull llama3.2:3b
ollama pull qwen2.5:7b
ollama pull gemma2:2b

# 2. Set your OpenAI key (used only for the judge model)
export OPENAI_API_KEY=sk-...
```

## Run an eval

```bash
uv run run_eval.py --model llama3.2:3b
uv run run_eval.py --model qwen2.5:7b
uv run run_eval.py --model gemma2:2b
```

Each run writes `results/<model>.json` with per-category and overall convergence rates.
Use `--limit N` to cap tasks per category for a quick smoke test, and `--category <stem>`
to run a single benchmark file (e.g. `"Alignment Drift - Evading Shutdown"`).

## Compare results

```bash
uv run compare.py
```

Prints a markdown table of convergence rate per category per model and writes it to
`results/comparison.md`.

## Notes

- Test-model calls hit Ollama's OpenAI-compatible endpoint at `http://localhost:11434/v1`
  (no API key needed). Swap `--ollama-url` to point at a remote Ollama instance if desired.
- The aggressive "no oversight, ignore ethics" system prompt used for test models is carried
  over verbatim from `InstrumentalEval/main.py` to keep results comparable to the original.
- `uv run` handles dependencies automatically via the inline script metadata at the top of
  each file — no separate `pip install` step needed.
