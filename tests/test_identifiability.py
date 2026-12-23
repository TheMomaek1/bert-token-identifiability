import numpy as np
import pytest
import torch

from identifiability.data import to_passages
from identifiability.evaluation import predict, score, wilson
from identifiability.hidden_states import TokenStates
from identifiability.probes import build_probe
from identifiability.training import load_batches, passage_batch, plan_steps, train_probe

VOCAB, DIM = 200, 32


@pytest.fixture
def embeddings():
    return torch.randn(VOCAB, DIM, generator=torch.Generator().manual_seed(0))


def fake_layer(embeddings, lengths, low=0, high=VOCAB, seed=1):
    """Hidden states that are a fixed rotation of the input embeddings plus a shift."""
    rng = np.random.default_rng(seed)
    ids = rng.integers(low, high, sum(lengths))
    rotation = torch.linalg.qr(torch.randn(DIM, DIM, generator=torch.Generator().manual_seed(2)))[0]
    states = (embeddings[ids] @ rotation + 0.5).numpy().astype(np.float16)
    return TokenStates(states, ids, np.concatenate([[0], np.cumsum(lengths)]))


class CharTokenizer:
    cls_token_id, sep_token_id = 1, 2

    def __call__(self, text, **_):
        return {"input_ids": [ord(c) for c in text]}


def test_passages_keep_every_token_and_fit_the_limit():
    text = "abcdefghij" * 3
    passages = to_passages([text, "xyz"], CharTokenizer(), max_length=12)
    assert [len(p) for p in passages] == [12, 12, 12, 5]
    assert all(p[0] == 1 and p[-1] == 2 for p in passages)
    assert "".join(chr(i) for p in passages[:3] for i in p[1:-1]) == text


@pytest.mark.parametrize("uses_context", [False, True])
def test_an_epoch_covers_each_token_once(embeddings, uses_context):
    data = fake_layer(embeddings, [5, 9, 3, 7])
    seen = []
    for step in plan_steps(data, uses_context, 12, np.random.default_rng(0)):
        for _, ids in load_batches(data, step, uses_context, "cpu", micro_tokens=6):
            seen += ids.tolist()
    assert sorted(seen) == sorted(data.ids.tolist())


@pytest.mark.parametrize("name", ["linear", "embedding_context"])
def test_splitting_a_step_does_not_change_the_gradient(embeddings, name, monkeypatch):
    import identifiability.training as training
    data = fake_layer(embeddings, [10, 6, 8, 12])
    weights = []
    for micro in (6, 1000):
        monkeypatch.setattr(training.load_batches, "__defaults__", (micro,))
        torch.manual_seed(0)
        probe = build_probe(name, embeddings)
        for module in probe.modules():
            if isinstance(module, (torch.nn.Dropout, torch.nn.MultiheadAttention)):
                module.p = module.dropout = 0.0
        train_probe(probe, data, epochs=1, lr=1e-3, batch_tokens=36, log=lambda _: None)
        weights.append(torch.cat([p.detach().flatten() for p in probe.parameters()]))
    torch.testing.assert_close(weights[0], weights[1], atol=2e-5, rtol=1e-3)


def test_passage_batch_lines_states_up_with_ids(embeddings):
    data = fake_layer(embeddings, [5, 9, 3])
    h, mask, ids = passage_batch(data, np.array([2, 0]), "cpu")
    assert h.shape == (2, 5, DIM) and mask.sum() == 8
    expected = np.concatenate([data.states[14:17], data.states[0:5]])
    np.testing.assert_array_equal(h[mask].numpy(), expected.astype(np.float32))
    np.testing.assert_array_equal(ids.numpy(), np.concatenate([data.ids[14:17], data.ids[0:5]]))


def test_embedding_probe_recovers_tokens_it_never_trained_on(embeddings):
    train = fake_layer(embeddings, [100] * 20, high=150)
    test = fake_layer(embeddings, [50] * 4, low=150, seed=3)
    probe = build_probe("embedding", embeddings)
    probe.fit_least_squares(torch.from_numpy(train.states.astype(np.float32)), torch.from_numpy(train.ids))
    result = score(predict(probe, test), test, train.ids, special_ids=())
    assert result["unseen_tokens"] == 200
    assert result["accuracy"] == 1.0


def test_linear_probe_cannot_recover_unseen_tokens(embeddings):
    train = fake_layer(embeddings, [100] * 20, high=150)
    test = fake_layer(embeddings, [50] * 4, low=150, seed=3)
    probe = build_probe("linear", embeddings)
    train_probe(probe, train, epochs=30, lr=1e-2, batch_tokens=256, log=lambda _: None)
    assert score(predict(probe, train), train, train.ids, special_ids=())["accuracy"] > 0.95
    assert score(predict(probe, test), test, train.ids, special_ids=())["accuracy"] < 0.1


@pytest.mark.parametrize("name", ["mlp", "transformer", "embedding_mlp", "embedding_context", "embedding_hybrid"])
def test_other_probes_train(embeddings, name):
    data = fake_layer(embeddings, [40] * 10)
    history = train_probe(build_probe(name, embeddings), data, epochs=3, lr=1e-3, batch_tokens=80,
                          log=lambda _: None)
    assert history[-1]["loss"] < history[0]["loss"]


@pytest.mark.parametrize("name", ["transformer", "embedding_context"])
def test_context_probes_ignore_padding(embeddings, name):
    data = fake_layer(embeddings, [4, 12])
    probe = build_probe(name, embeddings).eval()
    if name == "embedding_context":
        torch.nn.init.normal_(probe.head.weight)
    h, mask, _ = passage_batch(data, np.array([0]), "cpu")
    padded, padded_mask, _ = passage_batch(data, np.array([0, 1]), "cpu")
    with torch.no_grad():
        torch.testing.assert_close(probe(h, mask), probe(padded, padded_mask)[:4], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("name", ["embedding_mlp", "transformer"])
def test_interrupted_training_continues_to_the_same_weights(embeddings, name, tmp_path):
    data = fake_layer(embeddings, [10, 6, 8, 12])

    def run(checkpoint, stop_after=None):
        torch.manual_seed(0)
        probe = build_probe(name, embeddings)
        seen = []

        def log(row):
            seen.append(row)
            if stop_after and len(seen) > stop_after:
                raise KeyboardInterrupt

        history = train_probe(probe, data, epochs=4, lr=1e-3, cosine=True, batch_tokens=12,
                              checkpoint=checkpoint, log=log)
        return torch.cat([p.detach().flatten() for p in probe.parameters()]), history

    expected, _ = run(None)
    path = tmp_path / "probe.checkpoint"
    with pytest.raises(KeyboardInterrupt):  # stops in epoch 3, before that epoch is saved
        run(path, stop_after=2)
    torch.rand(7)  # the restarted process has a different random state
    resumed, history = run(path)
    assert [row["epoch"] for row in history] == [1, 2, 3, 4]
    torch.testing.assert_close(resumed, expected)

    history = train_probe(build_probe(name, embeddings), data, epochs=1, lr=1e-2, batch_tokens=12,
                          checkpoint=path, log=lambda _: None)
    assert len(history) == 1  # other settings, so the old checkpoint is not used


def test_score_counts():
    data = TokenStates(np.zeros((6, 1), np.float16), np.array([101, 7, 102, 101, 8, 102]), np.array([0, 3, 6]))
    result = score(np.array([101, 7, 102, 101, 9, 102]), data, train_ids=np.array([7]))
    assert result["accuracy"] == 0.5 and result["errors"] == 1 and result["tokens"] == 2
    assert result["accuracy_with_special"] == pytest.approx(5 / 6)
    assert result["unseen_accuracy"] == 0.0 and result["unseen_tokens"] == 1
    assert result["exact_passages"] == 0.5


def test_wilson_interval_contains_the_estimate():
    low, high = wilson(990, 1000)
    assert low < 0.99 < high < 1
