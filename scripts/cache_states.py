"""Step 1: download text, run BERT over it once, and store the hidden states."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from identifiability.data import SPLITS, load_texts, to_passages
from identifiability.hidden_states import cache_split

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", default="bert-base-uncased", help="Hugging Face name or local folder")
parser.add_argument("--layers", type=int, nargs="+", default=[1, 5, 9, 12])
parser.add_argument("--source", choices=["squad", "wikicorpus"], default="squad",
                    help="wikicorpus repeats the original notebook's 20,000 articles and wants a GPU")
parser.add_argument("--train-tokens", type=int, default=1_000_000, help="training budget for squad")
parser.add_argument("--cache", type=Path, default=Path("cache"))
parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model)
encoder = AutoModel.from_pretrained(args.model)
texts = load_texts(args.cache / "downloads", source=args.source, seed=args.seed)

info = {"model": "bert-base-uncased", "source": args.source, "seed": args.seed, "splits": {}}
for split in SPLITS:
    first_only = args.source == "wikicorpus" and split in ("train", "val", "wikipedia")
    passages = to_passages(texts[split], tokenizer, first_only=first_only)
    if split == "train" and args.source == "squad":  # keep whole passages, in a random order, up to the budget
        order = np.random.default_rng(args.seed).permutation(len(passages))
        passages = [passages[i] for i in order]
        keep = int(np.searchsorted(np.cumsum([len(p) for p in passages]), args.train_tokens)) + 1
        passages = passages[:keep]
    info["splits"][split] = {
        "documents": len(texts[split]),
        "passages": len(passages),
        "tokens": int(sum(len(p) for p in passages)),
    }
    print(split, info["splits"][split], flush=True)
    cache_split(encoder, passages, args.layers, args.cache / split, device=args.device,
                batch_tokens=65536 if args.device == "cuda" else 8192)

# The probes score tokens against this matrix, which ships with the public model.
np.save(args.cache / "embeddings.npy", encoder.get_input_embeddings().weight.detach().cpu().numpy())
(args.cache / "info.json").write_text(json.dumps(info, indent=2))
