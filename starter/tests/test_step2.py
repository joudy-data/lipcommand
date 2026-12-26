"""Step 2: train and predict. Run: uv run python -m pytest tests/test_step2.py"""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lipcmd.classifier import CommandModel, check_counts, train_model
from lipcmd.errors import NotEnoughSamples


def fake_vectors(labels, n, seed=0):
    rng = np.random.default_rng(seed)
    centers = {name: rng.normal(size=12) * 3 for name in labels}
    return {
        name: [centers[name] + rng.normal(size=12) for _ in range(n)] for name in labels
    }


def test_training_needs_two_commands_with_enough_samples():
    with pytest.raises(NotEnoughSamples):
        check_counts({"open": 9}, min_samples=5)
    with pytest.raises(NotEnoughSamples, match="close"):
        check_counts({"open": 9, "close": 3}, min_samples=5)


@pytest.mark.parametrize("labels", [["no", "yes"], ["a", "b", "c"]])
def test_numpy_prediction_equals_scikit_learn(labels, tmp_path):
    vectors = fake_vectors(labels, 8)
    model = train_model(vectors, version=3, min_samples=5, folds=4)
    model.save(tmp_path / "m.npz")
    loaded = CommandModel.load(tmp_path / "m.npz")
    x = np.array([v for name in labels for v in vectors[name]])
    y = [name for name in labels for _ in vectors[name]]
    reference = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    reference.fit(x, y)
    for row, probs in zip(x, reference.predict_proba(x)):
        ours = loaded.predict(row, min_confidence=0.0).scores
        assert np.allclose([ours[c] for c in reference.classes_], probs, atol=1e-3)
    assert loaded.version == 3 and loaded.labels == sorted(labels)
