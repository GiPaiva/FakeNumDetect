import os

import numpy as np
import pytest

from fakenumdetect.preprocessamento.ModuleLoaderFakeData import load_fakedata
from fakenumdetect.estatisticas.ModuleBenford import analyze_first_digit

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "fakedata_sample.csv")


@pytest.fixture
def bundle():
    return load_fakedata(FIXTURE_PATH)


def test_load_fakedata_shapes(bundle):
    # valores confirmados contra a amostra real extraida do FakeData original
    assert bundle.X.shape == (16, 20)
    assert bundle.y.shape == (16,)
    assert (bundle.y == 0).sum() == 8   # 'real'
    assert (bundle.y == 1).sum() == 8   # 'phony'


def test_load_fakedata_name_inferred_from_filename(bundle):
    assert bundle.name == "fakedata_sample"


def test_load_fakedata_no_validation_split(bundle):
    # split simples 50/50, sem validacao (dataset pequeno)
    assert len(bundle.val_idx) == 0


def test_load_fakedata_train_only_reals(bundle):
    assert (bundle.y_train == 1).sum() == 0


def test_load_fakedata_test_has_all_fabricated(bundle):
    assert (bundle.y_test == 1).sum() == 8


def test_load_fakedata_splits_disjoint_and_complete(bundle):
    train_set = set(bundle.train_idx.tolist())
    val_set = set(bundle.val_idx.tolist())
    test_set = set(bundle.test_idx.tolist())
    assert train_set.isdisjoint(test_set)
    assert train_set | val_set | test_set == set(range(len(bundle.y)))


def test_load_fakedata_feature_names_exclude_label_column(bundle):
    assert "labels" not in bundle.feature_names
    assert bundle.feature_names[0] == "OR4F5"


def test_load_fakedata_missing_label_column_raises(tmp_path):
    bad_csv = tmp_path / "sem_label.csv"
    bad_csv.write_text("gene1,gene2\n0.1,0.2\n0.3,0.4\n")
    with pytest.raises(ValueError):
        load_fakedata(str(bad_csv))


def test_load_fakedata_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_fakedata("caminho/que/nao/existe.csv")


def test_load_fakedata_integrates_with_benford(bundle):
    """Teste de integracao: FakeData e justamente o dataset pensado para
    Benford/Terminacao de Digitos, confirma que o X do bundle alimenta
    o modulo estatistico sem adaptacao extra."""
    # usa os valores de um gene (coluna) como entrada do Benford
    coluna = bundle.X[:, 0]
    result = analyze_first_digit(coluna)
    assert result["n"] > 0
    assert 0 <= result["mad"]