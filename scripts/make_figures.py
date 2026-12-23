"""Turn results/full/*.json into the README's figures and tables."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
LAYERS = [1, 5, 9, 12]
NAMES = {
    "linear": "Linear (notebook)", "mlp": "MLP (notebook)", "transformer": "Transformer (notebook)",
    "linear_new": "Linear, new training", "mlp_new": "MLP, new training",
    "embedding": "Embedding", "embedding_mlp": "Embedding + MLP", "embedding_context": "Embedding + context",
    "embedding_hybrid": "Embedding + free rows",
}
SPLITS = {"wikipedia": "Wikipedia", "dbpedia": "DBpedia", "imdb": "IMDB"}
SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e4e4e4"
OLD, RETRAINED, NEW = "#257de0", "#00b894", "#f47230"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE})


def load(folder: Path) -> dict:
    results = {}
    for path in folder.glob("layer*.json"):
        layer, name = path.stem.removeprefix("layer").split("_", 1)
        if name in NAMES:
            results[name, int(layer)] = json.loads(path.read_text())
    return results


def last_layer_errors(results, out: Path):
    """Errors per 10,000 test tokens at layer 12, one dot per probe."""
    groups = [("Notebook's probes", OLD, ["linear", "mlp", "transformer"]),
              ("Same probes, new training", RETRAINED, ["linear_new", "mlp_new"]),
              ("New probes", NEW, ["embedding", "embedding_mlp", "embedding_context"])]
    rows = [(name, color, label) for label, color, names in groups for name in names if (name, 12) in results]
    fig, ax = plt.subplots(figsize=(7.2, 3.7), dpi=200)
    shown = set()
    for y, (name, color, label) in enumerate(rows):
        s = results[name, 12]["scores"]["wikipedia"]
        rate = 1e4 * s["errors"] / s["tokens"]
        ax.plot(rate, y, "o", ms=10, color=color, zorder=3, label=None if label in shown else label)
        ax.annotate(f"{rate:.1f}" if rate < 100 else f"{rate:.0f}", (rate, y), xytext=(10, 0),
                    textcoords="offset points", va="center", color=INK)
        shown.add(label)
    ax.set_yticks(range(len(rows)), [NAMES[name].split(" (")[0].split(",")[0] for name, _, _ in rows], color=INK)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(1, 1000)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Wrong tokens per 10,000 (log scale)")
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="upper center", ncols=3,
               handletextpad=0.2, columnspacing=1.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "last_layer_errors.png")


def unseen_tokens(results, out: Path):
    """DBpedia tokens that never appear in the training text, by layer."""
    fig, ax = plt.subplots(figsize=(7.2, 3.7), dpi=200)
    for name, color in (("embedding", NEW), ("embedding_context", "#6a4ce2"), ("embedding_hybrid", RETRAINED)):
        values = [100 * results[name, k]["scores"]["dbpedia"]["unseen_accuracy"] for k in LAYERS]
        ax.plot(LAYERS, values, color=color, lw=2, marker="o", ms=9, mec=SURFACE, mew=2, clip_on=False, zorder=3)
        ax.annotate(f"{NAMES[name]}  {values[-1]:.0f}%", (LAYERS[-1], values[-1]), xytext=(10, 0),
                    textcoords="offset points", va="center", color=INK)
    ax.set_xticks(LAYERS)
    ax.set_xlim(0.6, 12)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("BERT layer the hidden states come from")
    ax.set_ylabel("Unseen tokens recovered")
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=10)
    fig.tight_layout()
    fig.savefig(out / "unseen_tokens.png")


def pct(value: float, digits: int = 2) -> str:
    return f"{100 * value:.{digits}f}%"


def tables(results) -> str:
    lines = ["| Probe, layer 12 | Trained weights | Accuracy | Wrong tokens | Passages with no error |",
             "|---|---|---|---|---|"]
    for name in NAMES:
        if (name, 12) in results:
            r = results[name, 12]
            s = r["scores"]["wikipedia"]
            lines.append(f"| {NAMES[name]} | {r['parameters'] / 1e6:.1f}M | {pct(s['accuracy'], 3)} "
                         f"| {s['errors']:,} | {pct(s['exact_passages'], 1)} |")
    lines += ["", "| Layer | " + " | ".join(f"{label} wrong tokens" for label in SPLITS.values()) + " |", "|---|---|---|---|"]
    for layer in LAYERS:
        if ("embedding_context", layer) in results:
            scores = results["embedding_context", layer]["scores"]
            lines.append(f"| {layer} | " + " | ".join(f"{scores[s]['errors']:,}" for s in SPLITS) + " |")
    lines += ["", "| Probe, layer 12 | " + " | ".join(SPLITS.values()) + " | DBpedia, unseen tokens |", "|---|---|---|---|---|"]
    for name in NAMES:
        if (name, 12) in results:
            scores = results[name, 12]["scores"]
            lines.append(f"| {NAMES[name]} | " + " | ".join(pct(scores[s]["accuracy"]) for s in SPLITS)
                         + f" | {pct(scores['dbpedia']['unseen_accuracy'], 1)} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "full")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    found = load(args.results)
    args.figures.mkdir(exist_ok=True)
    last_layer_errors(found, args.figures)
    unseen_tokens(found, args.figures)
    print(tables(found))
