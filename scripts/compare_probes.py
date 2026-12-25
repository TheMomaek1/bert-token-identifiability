"""Compare saved probe scores using only the Python standard library."""

import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results" / "full"
SPLITS = ("wikipedia", "dbpedia", "imdb")


def load_runs():
    metadata = json.loads((RESULTS / "data.json").read_text())
    runs = []
    for path in RESULTS.glob("layer*.json"):
        run = json.loads(path.read_text())
        if run["seed"] != metadata["seed"]:
            raise ValueError(f"Unexpected seed in {path.name}")
        for name in SPLITS:
            score = run["scores"][name]
            split = metadata["splits"][name]
            # Each passage has two boundary tokens excluded from token accuracy.
            if score["tokens"] != split["tokens"] - 2 * split["passages"]:
                raise ValueError(f"Token count mismatch in {path.name}, {name}")
            accuracy = 1 - score["errors"] / score["tokens"]
            if not math.isclose(accuracy, score["accuracy"]):
                raise ValueError(f"Accuracy mismatch in {path.name}, {name}")
        runs.append((run, path.name))
    return sorted(runs, key=lambda item: (-item[0]["layer"], item[0]["parameters"], item[1]))


def main():
    runs = load_runs()
    print("# Token recovery by layer and probe\n")
    print("Each row links to its training history and test scores. The first three "
          "metrics count **wrong tokens per 10,000** so corpora of different sizes "
          "are comparable. Lower is better. The last column reports **accuracy** on "
          "DBpedia token occurrences absent from probe training. Higher is better.\n")
    for layer in sorted({run["layer"] for run, _ in runs}, reverse=True):
        print(f"## Layer {layer}\n")
        print("| Probe | Training | Parameters | Wikipedia | DBpedia | IMDB | Unseen accuracy |")
        print("|---|---|---:|---:|---:|---:|---:|")
        for run, filename in runs:
            if run["layer"] != layer:
                continue
            scores = run["scores"]
            rates = [10000 * scores[s]["errors"] / scores[s]["tokens"] for s in SPLITS]
            name = run["probe"].replace("embedding_hybrid", "embedding + free rows")
            name = name.replace("_", " + ").replace("mlp", "MLP")
            print(f"| [{name}](full/{filename}) | {run['recipe']['name']} | "
                  f"{run['parameters']:,} | {rates[0]:.2f} | {rates[1]:.2f} | "
                  f"{rates[2]:.2f} | {scores['dbpedia']['unseen_accuracy']:.2%} |")
        print()
    print(f"Parameters count trainable probe weights only. All runs use seed {runs[0][0]['seed']}.\n")
    print("[Project](../README.md) | [Training recipes](../REPORT.md) | "
          "[Data splits](full/data.json) | [Rebuild this table](../scripts/compare_probes.py)")


if __name__ == "__main__":
    main()
