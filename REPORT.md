# BERT token recovery experiments

[Project overview](README.md) · [Compare all runs](results/comparison.md) · [Dataset counts](results/full/data.json)

Frozen `bert-base-uncased` supplies one hidden vector per token. The experiments compare how accurately different probes recover the token IDs. All Wikipedia scores below use the same 1,416,015 content tokens.

![Wrong tokens per 10,000 at layer 12 for each probe](figures/last_layer_errors.png)

## What changed from the notebook

The December 2026 rebuild retrains the [2025 notebook](notebooks/original_notebook.ipynb) baselines alongside new probes on the same data. The notebook's probes learn a separate output row for each of BERT's 30,522 vocabulary entries. That takes a lot of training, and tokens absent from training supply no positive examples for their output rows.

The new probes map a hidden state back into BERT's input embedding space and pick the closest token there. The embedding table is public and already covers the whole vocabulary, so only the map has to be learned. Looking up the nearest input embedding follows [Brunner et al. (2020)](https://arxiv.org/abs/1908.04211). Here the map starts from a least-squares fit and is then trained with cross-entropy.

Changing the training recipe reduces errors even with the original output layer. Switching to the embedding table and least-squares initialization reduces them further. The table counts layer 12 errors on Wikipedia.

| | Notebook's training | New training | New training + embedding table |
|---|---|---|---|
| Linear | 54,633 | 7,984 | 576 |
| MLP | 9,591 | 2,106 | 473 |

New training means steps of 4,096 tokens mixed across articles, a higher learning rate and a cosine decay, for 4 epochs instead of 15.

## Results

The layer 12 results below count trained probe weights only.

| Probe, layer 12 | Trained weights | Accuracy | Wrong tokens | Passages with no error |
|---|---|---|---|---|
| Linear (notebook) | 23.5M | 96.142% | 54,633 | 3.5% |
| MLP (notebook) | 31.3M | 99.323% | 9,591 | 29.0% |
| Transformer (notebook) | 37.6M | 99.877% | 1,738 | 74.4% |
| Linear, new training | 23.5M | 99.436% | 7,984 | 35.9% |
| MLP, new training | 31.3M | 99.851% | 2,106 | 69.1% |
| Embedding | 0.6M | 99.959% | 576 | 89.6% |
| Embedding + MLP | 3.7M | 99.967% | 473 | 91.3% |
| Embedding + context | 15.4M | 99.974% | 372 | 93.2% |
| Embedding + free rows | 66.2M | 99.894% | 1,508 | 77.0% |

The embedding + context probe makes more mistakes at deeper layers.

| Layer | Wikipedia wrong tokens | DBpedia wrong tokens | IMDB wrong tokens |
|---|---|---|---|
| 1 | 0 | 0 | 0 |
| 5 | 0 | 580 | 9 |
| 9 | 37 | 1,643 | 43 |
| 12 | 372 | 1,914 | 227 |

### Text unlike the training data

All probes were trained on Wikipedia articles only. DBpedia abstracts are full of rare names, and IMDB reviews are informal.

| Probe, layer 12 | Wikipedia | DBpedia | IMDB | DBpedia, unseen tokens |
|---|---|---|---|---|
| Linear (notebook) | 96.14% | 93.09% | 93.29% | 0.0% |
| MLP (notebook) | 99.32% | 96.97% | 98.43% | 0.0% |
| Transformer (notebook) | 99.88% | 97.97% | 99.56% | 0.0% |
| Linear, new training | 99.44% | 97.22% | 98.85% | 0.0% |
| MLP, new training | 99.85% | 97.80% | 99.59% | 0.0% |
| Embedding | 99.96% | 99.58% | 99.88% | 78.8% |
| Embedding + MLP | 99.97% | 99.21% | 99.90% | 57.2% |
| Embedding + context | 99.97% | 99.22% | 99.92% | 56.5% |
| Embedding + free rows | 99.89% | 98.07% | 99.66% | 0.0% |

The last column covers the 4,096 DBpedia token occurrences whose vocabulary entry never appears in the training text. Probes with their own output rows get none of them. The plain embedding probe gets 79%, more than the larger versions, which fit the training vocabulary more closely. "Free rows" is an embedding probe with learned output rows added back, and it loses the ability again.

![Share of unseen DBpedia tokens recovered, by layer](figures/unseen_tokens.png)

## What this does and does not show

- The probes read **one vector per token**. Systems that store token-level vectors, such as late-interaction search indexes, are the closest real case. Most vector databases store a single pooled vector per passage, which this project does not test. [Morris et al. (2023)](https://arxiv.org/abs/2310.06816) study that case.
- The results are for `bert-base-uncased`. Capital letters and accents are lost in its tokenizer, before the first layer.
- Each probe was trained once, with one seed. Small gaps, such as 473 against 372 errors, could change with another seed.
- The notebook's probes were retrained here with its settings, except that tokens are shuffled across articles and the transformer ignores padding. The transformer matches the notebook's saved 99.88%. The linear and MLP probes come out slightly higher than its 94.7% and 99.2%.
- Token accuracy excludes `[CLS]` and `[SEP]`. The [exact-passage metric](identifiability/evaluation.py) counts a passage only if every position, including those boundary tokens, is correct. The original notebook included both in token accuracy.

## Run it

Use Python 3.10 or newer. The published scores are already in `results/full/`. To rebuild the original plots and tables without training, run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python scripts/make_figures.py
```

### Small experiment

This uses Wikipedia paragraphs from SQuAD and can run on a CPU. It downloads the model and datasets. The demo uses the plain embedding probe.

```bash
python scripts/cache_states.py --source squad --layers 12
python scripts/run_probe.py --layer 12 --probe embedding
python scripts/demo.py "Any sentence you like."
```

### Full experiment

The original run took about four hours on an RTX 5070 with 12 GB of GPU memory. Allow roughly 60 GB of disk space. The [Colab notebook](notebooks/full_run_colab.ipynb) runs the same sequence.

```bash
python scripts/full_run.py
python scripts/make_figures.py --results cache/full/results --figures cache/full/figures
python scripts/demo.py "Any sentence you like." --weights cache/full/states/probes/layer12_embedding.pt
```

Full runs now store states and checkpoints in `cache/full/states/` and scores in `cache/full/results/`. This keeps the smaller example and published scores separate. Repeating the command resumes from saved epochs and skips completed probes in that run directory. Pass `--run-dir cache/another-run` for a fresh experiment and adjust subsequent paths accordingly. Caches created under the old layout are not discovered automatically.

Run `python -m pytest` for the test suite.

| Path | Contents |
|---|---|
| `identifiability/` | Data loading, hidden states, probes, training and scoring |
| `scripts/` | The steps above |
| `results/full/` | Scores and training history for every probe |
| `results/original_notebook.json` | The notebook's saved results |

## Data

The notebook sampled 20,000 training articles and 5,000 test articles from the English [Wikicorpus](https://www.cs.upc.edu/~nlp/wikicorpus/) (Reese et al., 2010). The experiment uses the first passage of each article, up to 512 tokens including boundary markers. Skipping empty documents leaves 19,964 training passages and 4,993 test passages. The other test sets are 4,000 DBpedia abstracts and 1,000 IMDB reviews from fast.ai's public dataset bucket.

## Authors

The original notebook is by Ege Kabasakaloglu, Junji Qu, Deeraj Pothapragada and Derek Zhao. Its dataset loader is adapted from Hugging Face's Wikicorpus script, under the Apache 2.0 license.
