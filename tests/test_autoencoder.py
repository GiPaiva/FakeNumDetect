import os

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from fakenumdetect.ml.ModuleAutoencoder import (
    build_autoencoder,
    train_autoencoder,
    reconstruction_error,
    anomaly_suspicion_score,
    determine_threshold,
    determine_threshold_mad,
)
from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.avaliacao.ModuleMetricas import evaluate, find_best_f1_threshold

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "4_breastw.npz")


def test_build_autoencoder_architecture_proportional():
    model = build_autoencoder(n_features=24, hidden_cap=256)
    # h1 = max(24//2,8)=12, h2 = max(24//8,4)=4
    first_linear = model.encoder[0]
    assert first_linear.in_features == 24
    assert first_linear.out_features == 12


def test_build_autoencoder_respects_hidden_cap():
    # com muitas features (ex.: FakeData, 17k genes), a primeira camada nao deve estourar o teto
    model = build_autoencoder(n_features=17156, hidden_cap=256)
    first_linear = model.encoder[0]
    assert first_linear.out_features == 256


def test_train_autoencoder_reduces_or_maintains_loss_over_time():
    rng = np.random.default_rng(0)
    X_train = rng.normal(size=(200, 5)).astype(np.float32)
    X_val = rng.normal(size=(50, 5)).astype(np.float32)

    model = build_autoencoder(n_features=5, random_state=0)
    result = train_autoencoder(model, X_train, X_val, epochs=30, patience=10)

    history = result["history"]
    assert len(history["train_loss"]) > 0
    # a perda de validacao da ultima epoca de fato registrada deve ser <= a da primeira
    assert history["val_loss"][-1] <= history["val_loss"][0]


def test_reconstruction_error_shape_and_nonnegative():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, 4)).astype(np.float32)
    model = build_autoencoder(n_features=4, random_state=1)
    errors = reconstruction_error(model, X)
    assert errors.shape == (30,)
    assert (errors >= 0).all()


def test_anomaly_suspicion_score_range():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(30, 4)).astype(np.float32)
    model = build_autoencoder(n_features=4, random_state=2)
    scores = anomaly_suspicion_score(model, X)
    assert scores.min() >= 0.0
    assert scores.max() <= 1.0


def test_determine_threshold_returns_float():
    rng = np.random.default_rng(3)
    X_val = rng.normal(size=(50, 4)).astype(np.float32)
    model = build_autoencoder(n_features=4, random_state=3)
    threshold = determine_threshold(model, X_val, percentile=95)
    assert isinstance(threshold, float)


def test_autoencoder_end_to_end_with_real_data():
    """Teste de integracao com dado real (breastw), usando o score BRUTO
    (reconstruction_error) para threshold+avaliacao, nao o
    anomaly_suspicion_score normalizado (ver aviso no modulo: normalizar
    val e teste separadamente quebra a comparabilidade do threshold)."""
    bundle = load_adbench(FIXTURE_PATH)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(bundle.X_train)
    X_val = scaler.transform(bundle.X_val)
    X_test = scaler.transform(bundle.X_test)

    model = build_autoencoder(n_features=X_train.shape[1], random_state=42)
    train_autoencoder(model, X_train, X_val, epochs=100, patience=10)

    test_errors = reconstruction_error(model, X_test)

    pr_auc_only = evaluate(bundle.y_test, test_errors, threshold=None)["pr_auc"]
    assert pr_auc_only > 0.9

    threshold_mad = determine_threshold_mad(model, X_val, k=3.0)
    result = evaluate(bundle.y_test, test_errors, threshold=threshold_mad)
    assert result["f1"] > 0.9  # com MAD + score bruto, o F1 e alto de verdade


def test_normalized_score_breaks_threshold_across_datasets_regression():
    """Teste de REGRESSAO: documenta e trava o bug real que encontramos,
    normalizar val e teste separadamente (cada um com seu proprio min/max)
    quebra a comparabilidade do threshold. Este teste falha se alguem
    reintroduzir esse padrao sem perceber."""
    bundle = load_adbench(FIXTURE_PATH)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(bundle.X_train)
    X_val = scaler.transform(bundle.X_val)
    X_test = scaler.transform(bundle.X_test)

    model = build_autoencoder(n_features=X_train.shape[1], random_state=42)
    train_autoencoder(model, X_train, X_val, epochs=100, patience=10)

    # jeito ERRADO (documentando o bug): normaliza val e teste separadamente
    val_scores_norm = anomaly_suspicion_score(model, X_val)
    threshold_bugado = float(np.percentile(val_scores_norm, 95))
    test_scores_norm = anomaly_suspicion_score(model, X_test)
    f1_bugado = evaluate(bundle.y_test, test_scores_norm, threshold=threshold_bugado)["f1"]

    # jeito CORRETO: score bruto, mesma escala em val e teste
    threshold_correto = determine_threshold(model, X_val, percentile=95)
    test_errors = reconstruction_error(model, X_test)
    f1_correto = evaluate(bundle.y_test, test_errors, threshold=threshold_correto)["f1"]

    # o jeito correto deve ser claramente melhor, confirma que o bug e real
    assert f1_correto > f1_bugado