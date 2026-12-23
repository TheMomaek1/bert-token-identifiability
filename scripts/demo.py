"""Read text back from BERT's final hidden states with the trained probe.

    python scripts/demo.py "Any sentence you like."

Needs a trained probe: run scripts/full_run.py, or scripts/run_probe.py --layer 12 --probe embedding.
"""

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from identifiability.probes import EmbeddingProbe

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("text")
parser.add_argument("--model", default="bert-base-uncased")
parser.add_argument("--weights", type=Path, default=ROOT / "cache" / "probes" / "layer12_embedding.pt")
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model)
encoder = AutoModel.from_pretrained(args.model).eval()
weights = torch.load(args.weights, weights_only=True)
correction = "mlp" if "head.weight" in weights else None
probe = EmbeddingProbe(encoder.get_input_embeddings().weight.detach(), correction).eval()
probe.load_state_dict({name: value.float() for name, value in weights.items()})

inputs = tokenizer(args.text, return_tensors="pt", truncation=True)
with torch.no_grad():
    states = encoder(**inputs).last_hidden_state[0]  # all the probe gets to see
    recovered = probe(states).argmax(-1)

original = inputs["input_ids"][0]
print("input:    ", tokenizer.decode(original[1:-1]))
print("recovered:", tokenizer.decode(recovered[1:-1]))
print(f"{int((original == recovered)[1:-1].sum())} of {len(original) - 2} tokens correct")
