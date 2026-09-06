import os

import numpy as np
import pytest

from fakenumdetect.preprocessamento.ModuleLoaderJarFraud import load_jarfraud

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "jarfraud_sample.csv")


@pytest.fixture
def bundle():
    return load_jarfraud(FIXTURE_PATH)


def test_load_jarfraud_shapes(bundle):
    # valores confirmados contra a amostra real extraida do JarFraud original
    assert bundle.X.shape == (23, 42)
    assert bundle.y.shape == (23,)
    assert (bundle.y == 0).sum() == 20
    assert (bundle.y == 1).sum() == 3


def test_load_jarfraud_name_inferred_from_filename(bundle):
    assert bundle.name == "jarfraud_sample"


def test_load_jarfraud_excludes_leakage_and_id_columns(bundle):
    for col in ("p_aaer", "fyear", "gvkey", "misstate"):
        assert col not in bundle.feature_names


def test_load_jarfraud_keeps_all_accounting_features(bundle):
    # 28 itens contabeis brutos + 14 indices financeiros = 42
    assert len(bundle.feature_names) == 42
    assert "at" in bundle.feature_names  # total assets, item classico
    assert "dch_wc" in bundle.feature_names  # indice derivado


def test_load_jarfraud_60_20_20_split_no_fraud_in_train_val(bundle):
    assert (bundle.y_train == 1).sum() == 0
    assert (bundle.y_val == 1).sum() == 0


def test_load_jarfraud_test_has_all_fraud(bundle):
    assert (bundle.y_test == 1).sum() == 3


def test_load_jarfraud_splits_disjoint_and_complete(bundle):
    train_set = set(bundle.train_idx.tolist())
    val_set = set(bundle.val_idx.tolist())
    test_set = set(bundle.test_idx.tolist())
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert train_set | val_set | test_set == set(range(len(bundle.y)))


def test_load_jarfraud_raw_records_keep_identifiers(bundle):
    assert len(bundle.raw_records) == 23
    assert "gvkey" in bundle.raw_records[0]
    assert "fyear" in bundle.raw_records[0]


def test_load_jarfraud_missing_label_column_raises(tmp_path):
    bad_csv = tmp_path / "sem_label.csv"
    bad_csv.write_text("act,ap\n1.0,2.0\n3.0,4.0\n")
    with pytest.raises(ValueError):
        load_jarfraud(str(bad_csv))


def test_load_jarfraud_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_jarfraud("caminho/que/nao/existe.csv")