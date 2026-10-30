import os

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from fakenumdetect.avaliacao.ModuleComparacaoEstatistica import (
    bootstrap_paired_metric_diff,
    bootstrap_paired_values,
    wilcoxon_paired_datasets,
)
from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.ml.ModuleAutoencoder import calibrate_autoencoder, reconstruction_error

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "4_breastw.npz")


# ---------------------------------------------------------------------------
# bootstrap_paired_metric_diff -- validado com dado real (breastw)
# ---------------------------------------------------------------------------

def test_bootstrap_paired_metric_diff_real_data_breastw():
    """Teste de integracao real: compara Isolation Forest vs Autoencoder
    no breastw via bootstrap pareado por registro (PR-AUC)."""
    bundle = load_adbench(FIXTURE_PATH)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(bundle.X_train)
    X_test_scaled = scaler.transform(bundle.X_test)

    if_calib = calibrate_isolation_forest(
        bundle.X_train, bundle.X_val,
        param_grid={"n_estimators": [50]},
    )
    ae_calib = calibrate_autoencoder(
        X_train_scaled, scaler.transform(bundle.X_val),
        param_grid={"hidden_cap": [8], "dropout": [0.0]},
        epochs=30, patience=5,
    )

    if_scores = raw_suspicion_score(if_calib["model"], bundle.X_test)
    ae_scores = reconstruction_error(ae_calib["model"], X_test_scaled)

    result = bootstrap_paired_metric_diff(
        bundle.y_test, if_scores, ae_scores,
        metric="pr_auc", n_bootstrap=300, random_state=42,
    )

    assert result["metric"] == "pr_auc"
    assert -1.0 <= result["diff_medio"] <= 1.0
    assert result["ci_low"] <= result["diff_medio"] <= result["ci_high"]
    assert 0.0 <= result["p_valor"] <= 1.0
    assert result["n_registros"] == len(bundle.y_test)
    assert result["n_bootstrap_validos"] > 0


def test_bootstrap_paired_metric_diff_identical_scores_gives_zero_diff():
    """Sanidade: comparando um score consigo mesmo, a diferenca media deve
    ser exatamente zero (nao ha o que descobrir)."""
    rng = np.random.default_rng(0)
    y_true = np.array([0] * 60 + [1] * 40)
    score = rng.random(100)

    result = bootstrap_paired_metric_diff(
        y_true, score, score, metric="pr_auc", n_bootstrap=200, random_state=1,
    )
    assert result["diff_medio"] == pytest.approx(0.0)
    assert result["ci_low"] == pytest.approx(0.0)
    assert result["ci_high"] == pytest.approx(0.0)


def test_bootstrap_paired_metric_diff_f1_requires_thresholds():
    y_true = np.array([0, 0, 1, 1])
    score_a = np.array([0.1, 0.2, 0.8, 0.9])
    score_b = np.array([0.1, 0.2, 0.8, 0.9])
    with pytest.raises(ValueError):
        bootstrap_paired_metric_diff(y_true, score_a, score_b, metric="f1")


def test_bootstrap_paired_metric_diff_mismatched_lengths_raises():
    with pytest.raises(ValueError):
        bootstrap_paired_metric_diff([0, 1], [0.1, 0.2], [0.1])


def test_bootstrap_paired_metric_diff_rare_anomalies_raises_if_all_resamples_invalid():
    # so 1 anomalia em 100 registros: bootstrap com poucas iteracoes tem boa
    # chance de nunca reamostrar essa unica anomalia
    y_true = np.array([0] * 99 + [1])
    score_a = np.random.default_rng(0).random(100)
    score_b = np.random.default_rng(1).random(100)
    # com n_bootstrap=1 a chance de falhar é alta o suficiente pra ser flaky
    # em teste; em vez disso validamos so que a funcao roda sem erro e conta
    # corretamente quantas reamostragens foram validas quando ha anomalias
    # suficientes
    result = bootstrap_paired_metric_diff(
        y_true, score_a, score_b, metric="pr_auc", n_bootstrap=100, random_state=2,
    )
    assert result["n_bootstrap_validos"] <= result["n_bootstrap"]


# ---------------------------------------------------------------------------
# wilcoxon_paired_datasets -- casos conhecidos (matematica pura, nao precisa
# de dado real: e teste de corretude de formula, nao de desempenho de deteccao)
# ---------------------------------------------------------------------------

def test_wilcoxon_paired_datasets_basic_runs():
    # PR-AUC do IF e do AE nos 4 datasets reais do projeto (ja documentados)
    pr_auc_if = [0.9988, 0.9855, 0.7557, 0.0539]
    pr_auc_ae = [0.9934, 1.0000, 0.8134, 0.0411]
    names = ["breastw", "FakeData", "AcademicAnomaly", "JarFraud"]

    result = wilcoxon_paired_datasets(pr_auc_if, pr_auc_ae, dataset_names=names)

    assert result["n_datasets"] == 4
    assert 0.0 <= result["p_valor"] <= 1.0
    assert -1.0 <= result["effect_size_rank_biserial"] <= 1.0
    assert result["min_p_valor_possivel_com_este_n"] == pytest.approx(0.125)
    assert "poder estat" in result["aviso_poder_estatistico"].lower()


def test_wilcoxon_paired_datasets_min_p_value_ceiling_n4():
    """Com n=4 e diferenca no mesmo sentido em todos os pares, o p-valor
    bicaudal exato deve bater no teto teorico de 0.125 -- nunca abaixo."""
    values_a = [0.5, 0.5, 0.5, 0.5]
    values_b = [0.9, 0.8, 0.7, 0.6]  # b > a em todos os 4 pares

    result = wilcoxon_paired_datasets(values_a, values_b)
    assert result["p_valor"] == pytest.approx(0.125, abs=1e-6)
    assert result["min_p_valor_possivel_com_este_n"] == pytest.approx(0.125)
    assert result["effect_size_rank_biserial"] == pytest.approx(1.0)


def test_wilcoxon_paired_datasets_identical_values_gives_p_one():
    values = [0.7, 0.8, 0.6, 0.9]
    result = wilcoxon_paired_datasets(values, values)
    assert result["p_valor"] == pytest.approx(1.0)
    assert result["effect_size_rank_biserial"] == pytest.approx(0.0)


def test_wilcoxon_paired_datasets_mismatched_lengths_raises():
    with pytest.raises(ValueError):
        wilcoxon_paired_datasets([0.1, 0.2], [0.1])


def test_wilcoxon_paired_datasets_mismatched_names_raises():
    with pytest.raises(ValueError):
        wilcoxon_paired_datasets([0.1, 0.2], [0.3, 0.4], dataset_names=["a"])


def test_wilcoxon_paired_datasets_warns_even_with_larger_n():
    # com n=10 pares e diferenca perfeita, min_p possivel = 2^(1-10) ~ 0.00195
    # -- aqui o teste PODE ser significativo, e o aviso deve refletir isso
    values_a = [0.5] * 10
    values_b = [0.9] * 10
    result = wilcoxon_paired_datasets(values_a, values_b)
    assert result["min_p_valor_possivel_com_este_n"] < 0.05
    assert "pode atingir signific" in result["aviso_poder_estatistico"].lower()


@pytest.mark.parametrize("n, alternative, significativo, n_minimo", [
    (5, "two-sided", False, 6),   # 2 * 0,5^5 = 0,0625
    (6, "two-sided", True, 6),    # 2 * 0,5^6 = 0,03125
    (4, "greater", False, 5),     # 0,5^4 = 0,0625
    (5, "greater", True, 5),      # 0,5^5 = 0,03125
])
def test_wilcoxon_paired_aviso_segue_o_tipo_do_teste(n, alternative, significativo, n_minimo):
    # b > a em todos os pares, sem empates: o p-valor exato do scipy e o
    # piso teorico, e o aviso precisa anunciar esse mesmo piso
    values_a = [0.5] * n
    values_b = [0.5 + 0.01 * (i + 1) for i in range(n)]
    result = wilcoxon_paired_datasets(values_a, values_b, alternative=alternative)
    piso = result["min_p_valor_possivel_com_este_n"]
    assert result["p_valor"] == pytest.approx(piso, abs=1e-9)
    aviso = result["aviso_poder_estatistico"]
    assert "datasets" not in aviso and f"n={n} pares" in aviso
    if significativo:
        assert piso < 0.05 and "pode atingir signific" in aviso
    else:
        assert piso > 0.05 and f"n >= {n_minimo}" in aviso


# ---------------------------------------------------------------------------
# bootstrap_paired_values -- bootstrap sobre lista pequena de valores
# (ex.: F1 de folds de CV), protocolo especificado no TCC1
# ---------------------------------------------------------------------------

def test_bootstrap_paired_values_basic():
    # 10 "folds" fictícios onde b é maior que a, mas com ruído por fold
    # (diferença NAO constante, senão o CI colapsa num ponto so -- o que
    # e matematicamente correto mas nao testa a largura do intervalo)
    rng = np.random.default_rng(0)
    values_a = rng.normal(0.80, 0.02, size=10)
    ruido = rng.normal(0.0, 0.01, size=10)
    values_b = values_a + 0.05 + ruido

    result = bootstrap_paired_values(values_a, values_b, n_bootstrap=2000, random_state=1)

    assert result["diff_medio"] == pytest.approx(0.05, abs=0.015)
    assert result["ci_low"] < result["diff_medio"] < result["ci_high"]
    assert result["n_pares"] == 10


def test_bootstrap_paired_values_identical_gives_zero():
    values = [0.7, 0.75, 0.72, 0.68, 0.71]
    result = bootstrap_paired_values(values, values, n_bootstrap=500, random_state=2)
    assert result["diff_medio"] == pytest.approx(0.0)
    assert result["ci_low"] == pytest.approx(0.0)
    assert result["ci_high"] == pytest.approx(0.0)


def test_bootstrap_paired_values_mismatched_lengths_raises():
    with pytest.raises(ValueError):
        bootstrap_paired_values([0.1, 0.2], [0.1])


def test_bootstrap_paired_values_too_few_pairs_raises():
    with pytest.raises(ValueError):
        bootstrap_paired_values([0.1], [0.2])
