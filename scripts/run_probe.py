"""Step 2: train one probe on one layer and score it on every test set."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from identifiability.data import TEST_SPLITS
from identifiability.evaluation import predict, score
from identifiability.hidden_states import TokenStates, load_split
from identifiability.probes import build_probe
from identifiability.training import train_probe

PROBES = ["linear", "mlp", "transformer",
          "embedding", "embedding_mlp", "embedding_context", "embedding_hybrid"]
RECIPES = {
    # The original notebook: 128 whole passages per step at a constant learning rate.
    "notebook": {"epochs": 15, "lr": 1e-4, "cosine": False, "batch_passages": 128},
    # Smaller batches of tokens mixed across passages, a higher rate, and a cosine decay.
    "new": {"epochs": 4, "lr": 1e-3, "cosine": True, "batch_tokens": 4096},
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--probe", choices=PROBES, required=True)
parser.add_argument("--recipe", choices=RECIPES, help="default: new for embedding probes, notebook for the rest")
parser.add_argument("--layer", type=int, required=True)
parser.add_argument("--epochs", type=int, help="override the recipe")
parser.add_argument("--lr", type=float, help="override the recipe")
parser.add_argument("--train-tokens", type=int, help="use only the first N training tokens")
parser.add_argument("--stream", action="store_true",
                    help="read training states from disk as needed instead of loading them into memory")
parser.add_argument("--splits", nargs="+", default=["val", *TEST_SPLITS])
parser.add_argument("--cache", type=Path, default=Path("cache"))
parser.add_argument("--results", type=Path, default=Path("results"))
parser.add_argument("--tag", default="")
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

torch.manual_seed(args.seed)
default_recipe = "new" if args.probe.startswith("embedding") else "notebook"
recipe_name = args.recipe or default_recipe
recipe = dict(RECIPES[recipe_name])
recipe.update({k: v for k, v in (("epochs", args.epochs), ("lr", args.lr)) if v is not None})

train = load_split(args.cache, "train", args.layer)
if args.train_tokens:
    train = train.head(args.train_tokens)
if not args.stream:
    train = TokenStates(np.array(train.states), train.ids, train.offsets)
embeddings = torch.from_numpy(np.load(args.cache / "embeddings.npy"))
probe = build_probe(args.probe, embeddings).to(args.device)

suffix = "" if recipe_name == default_recipe else f"_{recipe_name}"
name = f"layer{args.layer}_{args.probe}{suffix}{args.tag}"
(args.cache / "probes").mkdir(exist_ok=True)
checkpoint = args.cache / "probes" / f"{name}.checkpoint"  # delete this to retrain from scratch

record = {"probe": args.probe, "layer": args.layer, "train_tokens": len(train), "seed": args.seed,
          "recipe": {"name": recipe_name, **recipe}, "parameters": sum(p.numel() for p in probe.parameters())}
if hasattr(probe, "fit_least_squares"):
    n = min(len(train), 200_000)
    probe.fit_least_squares(torch.from_numpy(train.states[:n].astype(np.float32)).to(args.device),
                            torch.from_numpy(train.ids[:n]).to(args.device))
    record["least_squares_only"] = score(
        predict(probe, load_split(args.cache, "val", args.layer), device=args.device),
        load_split(args.cache, "val", args.layer), train.ids)
if recipe["epochs"]:
    # Faster matrix products during training; scoring goes back to full float32.
    torch.set_float32_matmul_precision("high" if args.device == "cuda" else "medium")
    if "batch_passages" in recipe:
        recipe["batch_tokens"] = round(recipe.pop("batch_passages") * len(train) / train.n_passages)
    record["history"] = train_probe(probe, train, device=args.device, seed=args.seed,
                                    checkpoint=checkpoint, log=lambda row: print(row, flush=True), **recipe)
record["train_seconds"] = round(sum(row["seconds"] for row in record.get("history", [])), 1)

record["scores"] = {}
for split in args.splits:
    data = load_split(args.cache, split, args.layer)
    record["scores"][split] = score(predict(probe, data, device=args.device), data, train.ids)
    print(split, record["scores"][split], flush=True)

args.results.mkdir(parents=True, exist_ok=True)
(args.results / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")
torch.save(probe.state_dict(), args.cache / "probes" / f"{name}.pt")
checkpoint.unlink(missing_ok=True)
