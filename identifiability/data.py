"""Download the public text sets, split them by document, and tokenize them.

There are two sources of Wikipedia text:

* "wikicorpus" repeats the original notebook: 20,000 training and 5,000 test
  articles from the 2006 Wikicorpus dump, each cut to its first 512 tokens.
* "squad" is a much smaller download (SQuAD v1.1 paragraphs joined back into
  articles) for machines without a GPU.

No article is in more than one split. DBpedia abstracts and IMDB reviews are
only ever used for testing.
"""

import csv
import io
import json
import random
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

SQUAD = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/{}-v1.1.json"
WIKICORPUS = "https://www.cs.upc.edu/~nlp/wikicorpus/raw.en.tgz"
FASTAI = "https://s3.amazonaws.com/fast-ai-nlp/{}.tgz"

MAX_LENGTH = 512  # BERT's limit, counting [CLS] and [SEP]
SPLITS = ("train", "val", "wikipedia", "dbpedia", "imdb")
TEST_SPLITS = ("wikipedia", "dbpedia", "imdb")


def fetch(url: str, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / url.rsplit("/", 1)[-1]
    if not path.exists():
        print(f"downloading {url}")
        partial = path.with_suffix(".part")
        urllib.request.urlretrieve(url, partial)
        partial.rename(path)
    return path


def squad_articles(name: str, cache: Path) -> list[str]:
    data = json.loads(fetch(SQUAD.format(name), cache).read_text(encoding="utf-8"))["data"]
    return [" ".join(p["context"].strip() for p in article["paragraphs"]) for article in data]


def dbpedia_abstracts(cache: Path, n: int, seed: int) -> list[str]:
    with tarfile.open(fetch(FASTAI.format("dbpedia_csv"), cache)) as tar:
        raw = tar.extractfile("dbpedia_csv/test.csv").read().decode("utf-8")
    rows = [row[2].strip() for row in csv.reader(io.StringIO(raw))]
    return random.Random(seed).sample(rows, n)


def imdb_reviews(cache: Path, n: int, seed: int) -> list[str]:
    reviews = []
    with tarfile.open(fetch(FASTAI.format("imdb"), cache)) as tar:
        for member in tar:
            if member.isfile() and member.name.startswith(("imdb/test/pos/", "imdb/test/neg/")):
                reviews.append((member.name, tar.extractfile(member).read().decode("utf-8")))
    reviews.sort()
    picked = random.Random(seed).sample(reviews, n)
    return [text.replace("<br />", " ") for _, text in picked]


def wikicorpus_articles(path: Path):
    """Yield article bodies in archive order, parsed the way the notebook's loader did."""
    with tarfile.open(path) as tar:
        for member in tar:
            if not member.isfile():
                continue
            text = []
            for row in tar.extractfile(member):
                row = row.decode("latin-1")
                if row.startswith("ENDOFARTICLE"):
                    yield "\n".join(text).strip()
                    text = []
                elif not row.startswith(("<doc id", "</doc>")):
                    text.append(row)


def wikicorpus_splits(cache: Path, seed: int, n_train: int = 20_000, n_test: int = 5_000,
                      n_val: int = 500) -> dict[str, list[str]]:
    """Same train and test articles as the notebook, plus a validation set neither one uses."""
    path = fetch(WIKICORPUS, cache)
    total = sum(1 for _ in wikicorpus_articles(path))
    # datasets.Dataset.shuffle(seed) draws exactly this permutation.
    order = np.random.default_rng(seed).permutation(total)[:n_train + n_test + n_val]
    wanted = {int(article): place for place, article in enumerate(order)}
    picked = [""] * len(order)
    for i, text in enumerate(wikicorpus_articles(path)):
        if i in wanted:
            picked[wanted[i]] = text
    return {"train": picked[:n_train], "wikipedia": picked[n_train:n_train + n_test],
            "val": picked[n_train + n_test:]}


def squad_splits(cache: Path, seed: int, n_val: int = 10, n_test: int = 60) -> dict[str, list[str]]:
    """SQuAD's own dev articles all go to the test split."""
    articles = squad_articles("train", cache)
    random.Random(seed).shuffle(articles)
    return {"train": articles[n_val + n_test:], "val": articles[:n_val],
            "wikipedia": articles[n_val:n_val + n_test] + squad_articles("dev", cache)}


def load_texts(cache: Path, source: str = "squad", seed: int = 42,
               n_dbpedia: int = 4000, n_imdb: int = 1000) -> dict[str, list[str]]:
    """Return raw documents for every split."""
    wikipedia = wikicorpus_splits if source == "wikicorpus" else squad_splits
    return {
        **wikipedia(cache, seed),
        "dbpedia": dbpedia_abstracts(cache, n_dbpedia, seed),
        "imdb": imdb_reviews(cache, n_imdb, seed),
    }


def to_passages(texts: list[str], tokenizer, max_length: int = MAX_LENGTH,
                first_only: bool = False) -> list[np.ndarray]:
    """Tokenize each document and cut it into [CLS] ... [SEP] passages that fit the encoder.

    first_only keeps just the opening passage of each document, as the notebook did.
    """
    body = max_length - 2
    passages = []
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
        for start in range(0, min(len(ids), body) if first_only else len(ids), body):
            chunk = [tokenizer.cls_token_id, *ids[start:start + body], tokenizer.sep_token_id]
            passages.append(np.array(chunk, dtype=np.int64))
    return passages
