"""Regenerate the committed synthetic datasets: uv run python -m evals.decision_bench.generate"""

from evals.decision_bench.generate import write_synthetic

if __name__ == "__main__":
    for path in write_synthetic():
        print(f"wrote {path}")
