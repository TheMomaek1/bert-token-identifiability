# Recovering text from BERT's hidden states

BERT turns each token of a sentence into a vector and rewrites that vector at every layer. This project measures how much of the original text can still be read back from those vectors, by training small probes that predict the input token from a hidden state while BERT itself stays frozen.

The project started as a class project notebook. This repository turns it into scripts, adds probes that use BERT's own input embeddings, and adds stricter tests. **The full rerun is in progress, and its results will replace this note.**

## Run it

```bash
pip install -r requirements.txt
python scripts/full_run.py                      # GPU with 12 GB, about 60 GB of disk
```

For a smaller run without a GPU:

```bash
python scripts/cache_states.py --source squad
python scripts/run_probe.py --layer 12 --probe embedding_mlp
```

`pytest` runs the tests.

## Authors

The original notebook, [`notebooks/original_notebook.ipynb`](notebooks/original_notebook.ipynb), is by Ege Kabasakaloglu, Junji Qu, Deeraj Pothapragada and Derek Zhao. Its test results are saved in [`results/original_notebook.json`](results/original_notebook.json).
