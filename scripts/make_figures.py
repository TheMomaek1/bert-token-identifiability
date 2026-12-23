"""Step 3: turn results/*.json into the two figures and the tables in the README."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LAYERS = [1, 5, 9, 12]
NAMES = {"linear": "Linear", "mlp": "MLP", "transformer": "Transformer",
         "embedding": "Embedding", "embedding_mlp": "Embedding + MLP"}
TESTS = {"wikipedia": "Wikipedia", "dbpedia": "DBpedia", "imdb": "IMDB"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
COLORS = {"linear": "#257de0", "embedding": "#f47230", "mlp": "#00b894"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def load() -> dict:
    results = {}
    for path in (ROOT / "results").glob("layer*.json"):
        record = json.loads(path.read_text())
        if path.stem == f"layer{record['layer']}_{record['probe']}":
            results[record["probe"], record["layer"]] = record
    return results


def clean(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def errors_by_layer(results):
    """Share of tokens the probe gets wrong at each depth."""
    fig, ax = plt.subplots(figsize=(7.2, 4), dpi=200)
    for probe in ("linear", "embedding"):
        layers = [k for k in LAYERS if (probe, k) in results]
        rates = [100 * (1 - results[probe, k]["scores"]["wikipedia"]["accuracy"]) for k in layers]
        ax.plot(layers, rates, color=COLORS[probe], lw=2, marker="o", ms=8, mec="white", mew=2,
                solid_capstyle="round", label=f"{NAMES[probe]} probe", clip_on=False, zorder=3)
        ax.annotate(f"{rates[-1]:.2g}%", (layers[-1], rates[-1]), xytext=(10, 0),
                    textcoords="offset points", va="center", color=INK)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks(LAYERS)
    ax.set_xlabel("BERT layer the hidden states come from")
    ax.set_ylabel("Tokens recovered wrongly (log scale)")
    ax.grid(axis="y", color=GRID, lw=1)
    clean(ax)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "errors_by_layer.png")


def seen_and_unseen(results, layer=12):
    """Accuracy at the last layer on all tokens and on tokens absent from the training text."""
    probes = [p for p in ("linear", "mlp", "embedding") if (p, layer) in results]
    groups = [("accuracy", "All tokens"), ("unseen_accuracy", "Tokens never seen in training")]
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
    width = 0.2
    for i, probe in enumerate(probes):
        values = [100 * results[probe, layer]["scores"]["wikipedia"][key] for key, _ in groups]
        x = [g + (i - (len(probes) - 1) / 2) * (width + 0.02) for g in range(len(groups))]
        ax.bar(x, values, width, color=COLORS[probe], label=f"{NAMES[probe]} probe")
        for a, b in zip(x, values):
            ax.annotate(f"{b:.4g}%", (a, b), xytext=(0, 4), textcoords="offset points", ha="center", color=INK)
    ax.set_xticks(range(len(groups)), [label for _, label in groups])
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylim(0, 112)
    ax.grid(axis="y", color=GRID, lw=1)
    clean(ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncols=len(probes))
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "seen_and_unseen.png")


def pct(value, digits=2):
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def tables(results) -> str:
    lines = ["| Layer | Probe | Accuracy | Errors | Unseen tokens | Exact passages | Trained weights |",
             "|---|---|---|---|---|---|---|"]
    for layer in LAYERS:
        for probe in NAMES:
            if (probe, layer) in results:
                r = results[probe, layer]
                s = r["scores"]["wikipedia"]
                lines.append(f"| {layer} | {NAMES[probe]} | {pct(s['accuracy'], 3)} | {s['errors']:,} of {s['tokens']:,} "
                             f"| {pct(s['unseen_accuracy'])} | {pct(s['exact_passages'], 1)} | {r['parameters'] / 1e6:.1f}M |")
    lines += ["", "| Probe, layer 12 | " + " | ".join(TESTS.values()) + " |", "|---|" + "---|" * len(TESTS)]
    for probe in NAMES:
        if (probe, 12) in results:
            scores = results[probe, 12]["scores"]
            lines.append(f"| {NAMES[probe]} | " + " | ".join(pct(scores[t]["accuracy"], 3) for t in TESTS) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    found = load()
    (ROOT / "figures").mkdir(exist_ok=True)
    errors_by_layer(found)
    seen_and_unseen(found)
    print(tables(found))
