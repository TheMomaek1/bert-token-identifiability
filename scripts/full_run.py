"""Run everything on the original notebook's data. Safe to stop and start again.

    python scripts/full_run.py

Needs an NVIDIA GPU with about 12 GB and roughly 60 GB of free disk for cache/.
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEW = ("embedding", "embedding_mlp", "embedding_context", "embedding_hybrid")
RUNS = [(12, probe, None) for probe in NEW]
RUNS += [(12, "mlp", None), (12, "linear", None), (12, "mlp", "new"), (12, "linear", "new")]
RUNS += [(layer, probe, None) for layer in (9, 5, 1) for probe in NEW]
RUNS += [(12, "transformer", None)]

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--stream", action="store_true", help="for machines with less than about 24 GB of memory")
parser.add_argument("--run-dir", type=Path, default=ROOT / "cache" / "full",
                    help="directory for cached states, checkpoints and scores (default: cache/full)")
args = parser.parse_args()

# Keep fresh runs separate from the published scores and the smaller SQuAD demo.
cache, results = args.run_dir / "states", args.run_dir / "results"
if not (cache / "info.json").exists():
    subprocess.run([sys.executable, ROOT / "scripts" / "cache_states.py", "--source", "wikicorpus",
                    "--cache", cache], check=True)
results.mkdir(parents=True, exist_ok=True)
(results / "data.json").write_text((cache / "info.json").read_text())

for number, (layer, probe, recipe) in enumerate(RUNS, 1):
    name = f"layer{layer}_{probe}" + (f"_{recipe}" if recipe else "")
    if (results / f"{name}.json").exists():
        continue
    print(f"=== {number} of {len(RUNS)}: {name}", flush=True)
    command = [sys.executable, ROOT / "scripts" / "run_probe.py", "--layer", str(layer), "--probe", probe,
               "--cache", cache, "--results", results]
    command += ["--recipe", recipe] if recipe else []
    command += ["--stream"] if args.stream else []
    subprocess.run(command, check=True)
print("ALL DONE")
