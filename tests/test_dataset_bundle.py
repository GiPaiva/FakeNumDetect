import numpy as np
import pytest

from fakenumdetect.preprocessamento.ModuleDatasetBundle import (
    DatasetBundle,
    split_normal_anomaly,
)


def test_dataset_bundle_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        DatasetBundle(
            name="teste",
            X=np.zeros((10, 3)),
            y=np.zeros(5),
            feature_names=["f0", "f1", "f2"],
            train_idx=np.array([0]),
            val_idx=np.array([1]),
            test_idx=np.array([2]),
        )


def test_dataset_bundle_split_properties():
    X = np.arange(20).reshape(10, 2)
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1])
    bundle = DatasetBundle(
        name="teste",
        X=X,
        y=y,
        feature_names=["f0", "f1"],
        train_idx=np.array([0, 1]),
        val_idx=np.array([2, 3]),
        test_idx=np.array([4, 5, 6, 7, 8, 9]),
    )
    assert bundle.X_train.shape == (2, 2)
    assert list(bundle.y_test) == [0, 0, 1, 1, 1, 1]


def test_split_normal_anomaly_train_val_have_no_anomalies():
    y = np.array([0] * 60 + [1] * 20)  # 60 inliers, 20 anomalias
    train_idx, val_idx, test_idx = split_normal_anomaly(len(y), y, ratios=(0.6, 0.2, 0.2))

    assert (y[train_idx] == 1).sum() == 0
    assert (y[val_idx] == 1).sum() == 0


def test_split_normal_anomaly_test_has_all_anomalies():
    y = np.array([0] * 60 + [1] * 20)
    train_idx, val_idx, test_idx = split_normal_anomaly(len(y), y, ratios=(0.6, 0.2, 0.2))

    assert (y[test_idx] == 1).sum() == 20


def test_split_normal_anomaly_no_overlap_and_full_coverage():
    y = np.array([0] * 60 + [1] * 20)
    train_idx, val_idx, test_idx = split_normal_anomaly(len(y), y, ratios=(0.6, 0.2, 0.2))

    train_set, val_set, test_set = set(train_idx), set(val_idx), set(test_idx)
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert train_set | val_set | test_set == set(range(len(y)))


def test_split_normal_anomaly_without_labels():
    train_idx, val_idx, test_idx = split_normal_anomaly(100, y=None, ratios=(0.6, 0.2, 0.2))
    assert len(train_idx) + len(val_idx) + len(test_idx) == 100
    assert set(train_idx).isdisjoint(set(val_idx))


def test_split_normal_anomaly_invalid_ratios_raises():
    with pytest.raises(ValueError):
        split_normal_anomaly(100, y=None, ratios=(0.5, 0.2, 0.2))