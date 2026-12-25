# Recovering input tokens from BERT hidden states

How much of the input survives BERT’s final layer? Given one hidden vector per token, a PyTorch probe recovered **99.974% of 1,416,015 held-out Wikipedia tokens**. It reproduced **93.2% of passages** without a single error.

The probe reuses BERT’s frozen input embeddings. The best context-aware probe made **372 errors**, down from **1,738** for the strongest retrained notebook baseline on the same text. That’s **79% fewer errors**.

[Compare all 21 runs](results/comparison.md) · [Inspect the best Wikipedia run](results/full/layer12_embedding_context.json) · [Read the technical report](REPORT.md)

[![The context probe makes 372 Wikipedia errors. The plain embedding probe recovers 78.8% of unseen DBpedia tokens, versus 56.5% for the context probe.](figures/generalization.png)](results/comparison.md)

## Why the smaller probe matters

A conventional classifier learns one output row per vocabulary entry. The [embedding probe](identifiability/probes.py) learns a map back to BERT’s input space, then ranks tokens by cosine similarity against all 30,522 embeddings. A least-squares fit initializes the map before training with cross-entropy.

The plain version has **590,593 trainable parameters**. It recovered **78.8%** of the 4,096 DBpedia token occurrences whose IDs were absent from probe training. Adding contextual layers improved Wikipedia accuracy but reduced that unseen-token score to **56.5%**. The [training comparison](REPORT.md#what-changed-from-the-notebook) shows how much the original classifiers improved with the new training recipe alone.

## What the experiment measures

- **Depth.** Three probes made zero Wikipedia errors at layer 5. Errors increased at deeper layers.
- **Scope.** The input is a sequence of token vectors from `bert-base-uncased`. Recovery of a passage from one pooled vector was outside the experiment. The tokenizer also discards case and accents.
- **Evaluation.** Each configuration used one seed. [Token accuracy](identifiability/evaluation.py) excludes boundary tokens. Exact passage recovery includes them.

## Inspect the results

Run `python scripts/compare_probes.py` with Python 3.10+ to check token counts and compare error rates across Wikipedia, DBpedia and IMDB. It reads the saved JSON using only the standard library. The [experiment guide](REPORT.md#run-it) covers the CPU demo, GPU training and tests.

The [original 2025 notebook](notebooks/original_notebook.ipynb) is by Ege Kabasakaloglu, Junji Qu, Deeraj Pothapragada and Derek Zhao. The December 2026 rebuild adds embedding probes, training controls and cross-domain evaluation.
