# Token recovery by layer and probe

Each row links to its training history and test scores. The first three metrics count **wrong tokens per 10,000** so corpora of different sizes are comparable. Lower is better. The last column reports **accuracy** on DBpedia token occurrences absent from probe training. Higher is better.

## Layer 12

| Probe | Training | Parameters | Wikipedia | DBpedia | IMDB | Unseen accuracy |
|---|---|---:|---:|---:|---:|---:|
| [embedding](full/layer12_embedding.json) | new | 590,593 | 4.07 | 42.04 | 11.72 | 78.78% |
| [embedding + MLP](full/layer12_embedding_mlp.json) | new | 3,740,673 | 3.34 | 78.84 | 10.03 | 57.15% |
| [embedding + context](full/layer12_embedding_context.json) | new | 15,358,465 | 2.63 | 77.90 | 7.80 | 56.52% |
| [linear](full/layer12_linear.json) | notebook | 23,471,418 | 385.82 | 690.55 | 671.01 | 0.00% |
| [linear](full/layer12_linear_new.json) | new | 23,471,418 | 56.38 | 278.47 | 115.39 | 0.00% |
| [MLP](full/layer12_mlp.json) | notebook | 31,321,522 | 67.73 | 302.93 | 157.38 | 0.00% |
| [MLP](full/layer12_mlp_new.json) | new | 31,321,522 | 14.87 | 220.43 | 41.48 | 0.00% |
| [transformer](full/layer12_transformer.json) | notebook | 37,648,698 | 12.27 | 202.77 | 44.33 | 0.00% |
| [embedding + free rows](full/layer12_embedding_hybrid.json) | new | 66,249,729 | 10.65 | 192.55 | 33.88 | 0.00% |

## Layer 9

| Probe | Training | Parameters | Wikipedia | DBpedia | IMDB | Unseen accuracy |
|---|---|---:|---:|---:|---:|---:|
| [embedding](full/layer9_embedding.json) | new | 590,593 | 0.32 | 37.69 | 2.23 | 77.54% |
| [embedding + MLP](full/layer9_embedding_mlp.json) | new | 3,740,673 | 0.28 | 68.62 | 1.58 | 59.50% |
| [embedding + context](full/layer9_embedding_context.json) | new | 15,358,465 | 0.26 | 66.87 | 1.48 | 60.25% |
| [embedding + free rows](full/layer9_embedding_hybrid.json) | new | 66,249,729 | 2.51 | 169.31 | 12.85 | 0.00% |

## Layer 5

| Probe | Training | Parameters | Wikipedia | DBpedia | IMDB | Unseen accuracy |
|---|---|---:|---:|---:|---:|---:|
| [embedding](full/layer5_embedding.json) | new | 590,593 | 0.00 | 22.87 | 0.31 | 86.28% |
| [embedding + MLP](full/layer5_embedding_mlp.json) | new | 3,740,673 | 0.00 | 24.87 | 0.27 | 85.08% |
| [embedding + context](full/layer5_embedding_context.json) | new | 15,358,465 | 0.00 | 23.61 | 0.31 | 85.84% |
| [embedding + free rows](full/layer5_embedding_hybrid.json) | new | 66,249,729 | 0.62 | 166.67 | 3.57 | 0.12% |

## Layer 1

| Probe | Training | Parameters | Wikipedia | DBpedia | IMDB | Unseen accuracy |
|---|---|---:|---:|---:|---:|---:|
| [embedding](full/layer1_embedding.json) | new | 590,593 | 0.00 | 0.08 | 0.00 | 99.95% |
| [embedding + MLP](full/layer1_embedding_mlp.json) | new | 3,740,673 | 0.00 | 0.00 | 0.00 | 100.00% |
| [embedding + context](full/layer1_embedding_context.json) | new | 15,358,465 | 0.00 | 0.00 | 0.00 | 100.00% |
| [embedding + free rows](full/layer1_embedding_hybrid.json) | new | 66,249,729 | 0.30 | 109.56 | 1.37 | 34.28% |

Parameters count trainable probe weights only. All runs use seed 42.

[Project](../README.md) | [Training recipes](../REPORT.md) | [Data splits](full/data.json) | [Rebuild this table](../scripts/compare_probes.py)
