import os

import numpy as np
import pytest

from fakenumdetect.preprocessamento.ModuleDatasetBundle import (
    DatasetBundle,
    split_normal_anomaly,
    generate_kfold_semi_supervised,
)
from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "4_breastw.npz")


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


# ---------------------------------------------------------------------------
# generate_kfold_semi_supervised -- validado com dado real (breastw)
# ---------------------------------------------------------------------------

def test_generate_kfold_semi_supervised_real_data_breastw():
    """Teste de integracao real: gera 10-fold no breastw inteiro (nao so no
    split de teste) e confere as invariantes de design do fold semi-
    -supervisionado: treino/val sempre 100% inliers, teste com a fatia de
    anomalias daquele fold, sem overlap entre train/val/test DENTRO de
    cada fold, e cobertura completa do dataset pelos test_idx ao longo
    dos 10 folds (cada registro aparece no teste de exatamente 1 fold)."""
    bundle = load_adbench(FIXTURE_PATH)
    y = bundle.y

    folds = generate_kfold_semi_supervised(y, n_splits=10, random_state=42)

    assert len(folds) == 10

    todos_test_idx = []
    for f in folds:
        train_idx, val_idx, test_idx = f["train_idx"], f["val_idx"], f["test_idx"]

        # treino e pseudo-validacao devem ser 100% inliers
        assert (y[train_idx] == 1).sum() == 0
        assert (y[val_idx] == 1).sum() == 0
        assert len(train_idx) > 0
        assert len(val_idx) > 0

        # sem overlap dentro do fold
        assert set(train_idx).isdisjoint(set(val_idx))
        assert set(train_idx).isdisjoint(set(test_idx))
        assert set(val_idx).isdisjoint(set(test_idx))

        # metadados batem com os indices reais
        assert f["n_test"] == len(test_idx)
        assert f["n_anomalias_test"] == int((y[test_idx] == 1).sum())
        assert f["n_anomalias_test"] > 0  # breastw tem anomalias suficientes p/ 10 folds

        todos_test_idx.extend(test_idx.tolist())

    # cada registro do dataset aparece no teste de exatamente 1 fold
    assert sorted(todos_test_idx) == list(range(len(y)))


def test_generate_kfold_semi_supervised_reproducible():
    y = np.array([0] * 80 + [1] * 20)
    folds_a = generate_kfold_semi_supervised(y, n_splits=5, random_state=7)
    folds_b = generate_kfold_semi_supervised(y, n_splits=5, random_state=7)

    for fa, fb in zip(folds_a, folds_b):
        assert np.array_equal(fa["test_idx"], fb["test_idx"])
        assert np.array_equal(fa["train_idx"], fb["train_idx"])
        assert np.array_equal(fa["val_idx"], fb["val_idx"])


def test_generate_kfold_semi_supervised_too_few_anomalies_raises():
    y = np.array([0] * 95 + [1] * 3)  # so 3 anomalias, menos que n_splits
    with pytest.raises(ValueError):
        generate_kfold_semi_supervised(y, n_splits=10)


def test_generate_kfold_semi_supervised_val_fraction_respected():
    y = np.array([0] * 900 + [1] * 100)
    folds = generate_kfold_semi_supervised(y, n_splits=5, val_fraction=0.3, random_state=1)

    for f in folds:
        n_treino_total = len(f["train_idx"]) + len(f["val_idx"])
        proporcao_val = len(f["val_idx"]) / n_treino_total
        assert proporcao_val == pytest.approx(0.3, abs=0.02)


# ---------------------------------------------------------------------------
# generate_kfold_semi_supervised com calibracao -- validado com dado real
# ---------------------------------------------------------------------------

def test_generate_kfold_com_calibracao_real_data_breastw():
    """Fatia de calibracao deve ser rotulada (tem as duas classes), nunca
    sobrepor treino/val/teste, e nao vazar o fold de teste."""
    bundle = load_adbench(FIXTURE_PATH)
    y = bundle.y

    folds = generate_kfold_semi_supervised(
        y, n_splits=10, random_state=42, incluir_calibracao=True,
    )

    for f in folds:
        assert "calibracao_idx" in f
        calib_idx = f["calibracao_idx"]
        train_idx, val_idx, test_idx = f["train_idx"], f["val_idx"], f["test_idx"]

        # calibracao deve ter as duas classes (e o ponto principal dela)
        assert (y[calib_idx] == 1).sum() > 0
        assert (y[calib_idx] == 0).sum() > 0
        assert f["n_anomalias_calibracao"] == int((y[calib_idx] == 1).sum())
        assert f["n_calibracao"] == len(calib_idx)

        # sem overlap com nada
        assert set(calib_idx).isdisjoint(set(train_idx))
        assert set(calib_idx).isdisjoint(set(val_idx))
        assert set(calib_idx).isdisjoint(set(test_idx))

        # treino/val continuam 100% inliers (regra semi-supervisionada preservada)
        assert (y[train_idx] == 1).sum() == 0
        assert (y[val_idx] == 1).sum() == 0


def test_generate_kfold_com_calibracao_balanceada_por_padrao():
    y = np.array([0] * 900 + [1] * 100)
    folds = generate_kfold_semi_supervised(
        y, n_splits=5, random_state=1, incluir_calibracao=True,
    )
    for f in folds:
        calib_idx = f["calibracao_idx"]
        n_anom = int((y[calib_idx] == 1).sum())
        n_normais = int((y[calib_idx] == 0).sum())
        assert n_anom == n_normais  # calibracao_balanceada=True e o padrao


def test_generate_kfold_sem_calibracao_nao_tem_a_chave():
    y = np.array([0] * 90 + [1] * 10)
    folds = generate_kfold_semi_supervised(y, n_splits=5, random_state=1)
    for f in folds:
        assert "calibracao_idx" not in f


def test_generate_kfold_com_calibracao_nao_reduz_anomalias_do_teste():
    """As anomalias do fold de teste nao devem ser afetadas pela
    calibracao -- calibracao so mexe no 'resto' (fora do teste)."""
    y = np.array([0] * 900 + [1] * 100)
    folds_sem = generate_kfold_semi_supervised(y, n_splits=5, random_state=7)
    folds_com = generate_kfold_semi_supervised(y, n_splits=5, random_state=7, incluir_calibracao=True)

    for fs, fc in zip(folds_sem, folds_com):
        assert np.array_equal(fs["test_idx"], fc["test_idx"])
        assert fs["n_anomalias_test"] == fc["n_anomalias_test"]
