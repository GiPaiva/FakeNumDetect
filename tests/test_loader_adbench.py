import os

import numpy as np
import pytest

from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "4_breastw.npz")


@pytest.fixture
def bundle():
    return load_adbench(FIXTURE_PATH)


def test_load_adbench_shapes(bundle):
    # valores confirmados contra o dataset real do ADBench (breastw)
    assert bundle.X.shape == (683, 9)
    assert bundle.y.shape == (683,)
    assert (bundle.y == 0).sum() == 444
    assert (bundle.y == 1).sum() == 239


def test_load_adbench_name_inferred_from_filename(bundle):
    assert bundle.name == "4_breastw"


def test_load_adbench_train_val_only_inliers(bundle):
    assert (bundle.y_train == 1).sum() == 0
    assert (bundle.y_val == 1).sum() == 0


def test_load_adbench_test_has_all_anomalies(bundle):
    assert (bundle.y_test == 1).sum() == 239


def test_load_adbench_splits_are_disjoint_and_complete(bundle):
    train_set = set(bundle.train_idx)
    val_set = set(bundle.val_idx)
    test_set = set(bundle.test_idx)
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert train_set | val_set | test_set == set(range(len(bundle.y)))


def test_load_adbench_custom_name():
    bundle = load_adbench(FIXTURE_PATH, name="breastw_customizado")
    assert bundle.name == "breastw_customizado"


def test_load_adbench_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_adbench("caminho/que/nao/existe.npz")