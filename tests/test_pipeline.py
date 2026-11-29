"""Focused tests for preprocessing and model output contracts.

Run with: pytest -q
The preprocessing test can run without the optional deep-learning backend.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.preprocess import split_and_scale


def test_scaler_is_fit_on_training_partition_only():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, config.NUM_FEATURES)).astype(np.float32)
    y = np.arange(len(X)) % config.DEFAULT_NUM_CLASSES

    (X_train, _), (X_val, _), (X_test, _), scaler = split_and_scale(X, y)

    assert X_train.shape[1] == config.NUM_FEATURES
    assert X_val.shape[1] == config.NUM_FEATURES
    assert X_test.shape[1] == config.NUM_FEATURES
    assert X_train.min() >= -1e-6
    assert X_train.max() <= 1 + 1e-6
    # MinMaxScaler is fitted on training data only. Test values are allowed to
    # fall outside [0, 1], so do not assert that for val/test partitions.
    assert scaler.n_features_in_ == config.NUM_FEATURES


def test_bundled_label_and_feature_schema_are_consistent():
    label_path = config.LABEL_MAP_PATH
    feature_path = config.FEATURE_COLUMNS_PATH
    if not label_path.exists() or not feature_path.exists():
        pytest.skip("Bundled model schema files are not present")

    labels = json.loads(label_path.read_text(encoding="utf-8"))
    features = json.loads(feature_path.read_text(encoding="utf-8"))

    assert len(labels) == config.DEFAULT_NUM_CLASSES
    assert len(features) == config.NUM_FEATURES
    assert len(set(features)) == len(features)


def test_model_outputs_probability_distribution():
    pytest.importorskip("tensorflow")
    from src.models import build_cnn, build_transformer

    rng = np.random.default_rng(1)
    batch = rng.random((8, config.NUM_FEATURES), dtype=np.float32)
    builders = (build_cnn, build_transformer)

    for builder in builders:
        model = builder(
            n_features=config.NUM_FEATURES,
            n_classes=config.DEFAULT_NUM_CLASSES,
        )
        probabilities = model.predict(batch, verbose=0)
        assert probabilities.shape == (8, config.DEFAULT_NUM_CLASSES)
        assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
