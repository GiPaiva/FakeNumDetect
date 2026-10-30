import os

import numpy as np
import pytest

from fakenumdetect.preprocessamento.ModuleLoaderMacrOData import load_macrodata

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "AcademicAnomaly.npz")


@pytest.fixture
def bundle():
    return load_macrodata(FIXTURE_PATH)


def test_load_macrodata_shapes(bundle):
    # valores confirmados contra o dataset real enviado pelo usuario
    assert bundle.X.shape == (6421, 24)
    assert bundle.y.shape == (6421,)


def test_load_macrodata_name_inferred_from_filename(bundle):
    assert bundle.name == "AcademicAnomaly"


def test_load_macrodata_train_only_inliers(bundle):
    assert len(bundle.train_idx) == 2327
    assert (bundle.y_train == 1).sum() == 0


def test_load_macrodata_no_validation_split(bundle):
    # diferente do ADBench: MacrOData nao fornece split de validacao proprio
    assert len(bundle.val_idx) == 0


def test_load_macrodata_test_has_inliers_and_anomalies(bundle):
    assert len(bundle.test_idx) == 4094
    assert (bundle.y_test == 1).sum() == 1766
    assert (bundle.y_test == 0).sum() == 2328


def test_load_macrodata_train_test_no_overlap_and_full_coverage(bundle):
    train_set = set(bundle.train_idx.tolist())
    test_set = set(bundle.test_idx.tolist())
    assert train_set.isdisjoint(test_set)
    assert train_set | test_set == set(range(len(bundle.y)))


def test_load_macrodata_feature_names_extracted(bundle):
    assert len(bundle.feature_names) == 24
    assert bundle.feature_names[0] == "FIT101"


def test_load_macrodata_custom_name():
    bundle = load_macrodata(FIXTURE_PATH, name="academico_customizado")
    assert bundle.name == "academico_customizado"


def test_load_macrodata_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_macrodata("caminho/que/nao/existe.npz")