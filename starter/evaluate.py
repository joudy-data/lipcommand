"""How well does the model recognise YOUR commands? An honest measurement.

    uv run python evaluate.py
    uv run python evaluate.py --trim

Per command, the first recordings train the model and the last ones test it:
the test takes were recorded later, as in real use. Then the same split with
fewer training takes shows how many recordings are worth asking for.
"""

import argparse
from pathlib import Path

import numpy as np

from lipcmd import db, service
from lipcmd.classifier import train_model
from lipcmd.config import FeaturesConfig, load_config


def still_moving_at_end(points: np.ndarray) -> bool:
    """The lips still move in the last 4 frames: the word may have been cut."""
    motion = np.linalg.norm(np.diff(points, axis=0), axis=(1, 2))
    return bool(motion.max() > 0 and motion[-4:].max() > 0.5 * motion.max())


def split(vectors: dict, test_share: float) -> tuple[dict, dict]:
    train, test = {}, {}
    for name, items in vectors.items():
        n_test = max(1, round(len(items) * test_share))
        train[name], test[name] = items[:-n_test], items[-n_test:]
    return train, test


def accuracy(model, test: dict) -> tuple[float, list[tuple[str, str]]]:
    errors, total = [], 0
    for name, items in test.items():
        for vector in items:
            guess = model.predict(vector, min_confidence=0.0).label
            total += 1
            if guess != name:
                errors.append((name, guess))
    return 1 - len(errors) / total, errors


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--test-share", type=float, default=0.3)
    parser.add_argument("--trim", action="store_true", help="cut still frames first")
    parser.add_argument("--db", type=Path, help="another recordings database")
    args = parser.parse_args(argv)

    config = load_config()
    features = FeaturesConfig(
        steps=config.features.steps, trim=args.trim or config.features.trim
    )
    conn = db.connect(args.db or config.service.db_path)
    try:
        tracks = db.tracks_by_command(conn)
    finally:
        conn.close()
    vectors = service.vectors(tracks, features)
    cut = {
        name: [i + 1 for i, t in enumerate(items) if still_moving_at_end(t)]
        for name, items in tracks.items()
    }
    print(
        f"Takes that may be cut (lips still moving at the end): "
        f"{sum(map(len, cut.values()))} of {sum(map(len, tracks.values()))}; "
        f"record a little longer (record.py --seconds 2.0) if this is high"
    )
    train, test = split(vectors, args.test_share)
    # Numbers only: a line that mixes words and numbers can flip in a
    # right-to-left script.
    sizes = sorted({(len(train[n]), len(test[n])) for n in vectors})
    print(f"{len(vectors)} commands, trim={features.trim}")
    for n_train, n_test in sizes:
        print(f"{n_train} training takes and {n_test} test takes per command")

    model = train_model(train, 0, min_samples=2, folds=config.training.folds)
    acc, errors = accuracy(model, test)
    print(
        f"Later takes recognised: {acc:.0%} "
        f"(chance {1 / len(vectors):.0%}); cross-validated on the training "
        f"takes: {model.info['accuracy']:.0%}"
    )
    for true, guess in errors:
        print(f"  said {true!r}, recognised as {guess!r}")

    print("Fewer training takes per command:")
    smallest = min(len(items) for items in train.values())
    for shots in sorted({2, 3, 5, smallest}):
        if shots > smallest:
            continue
        few = {name: items[:shots] for name, items in train.items()}
        model = train_model(few, 0, min_samples=2, folds=2)
        print(f"  {shots:2d} takes: {accuracy(model, test)[0]:.0%}")
    print("Confusion on the later takes (rows: said, columns: recognised):")
    model = train_model(train, 0, min_samples=2, folds=config.training.folds)
    labels = model.labels
    # Numbers instead of words in the table: each line starts with Latin text,
    # so a right-to-left word can never flip a row.
    for number, name in enumerate(labels, start=1):
        print(f"  command {number} = {name}")
    print("  recognised: " + " ".join(f"{n:2d}" for n in range(1, len(labels) + 1)))
    for number, name in enumerate(labels, start=1):
        row = [
            sum(model.predict(v, 0.0).label == other for v in test[name])
            for other in labels
        ]
        print(f"  said {number:2d}:    " + " ".join(f"{n:2d}" for n in row))


if __name__ == "__main__":
    main()
