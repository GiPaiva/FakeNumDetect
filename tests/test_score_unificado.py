import os

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from fakenumdetect.pontuacao.ModuleScoreUnificado import (
    normalize_score,
    normalize_p_value,
    normalize_isolation_forest,
    normalize_score_sigmoide,
    calibrar_k_sigmoide,
    calibrate_weights,
    unified_score_average,
    unified_score_weighted,
)
from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.preprocessamento.ModuleDatasetBundle import generate_kfold_semi_supervised
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.ml.ModuleAutoencoder import calibrate_autoencoder, reconstruction_error
from fakenumdetect.estatisticas.ModuleBenford import benford_record_suspicion_score
from fakenumdetect.avaliacao.ModuleMetricas import evaluate

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "4_breastw.npz")


def test_normalize_score_range():
    score = np.array([5.0, 10.0, 15.0, 20.0])
    normalized = normalize_score(score)
    assert normalized.min() == 0.0
    assert normalized.max() == 1.0


def test_normalize_score_constant_returns_zeros():
    score = np.array([3.0, 3.0, 3.0])
    normalized = normalize_score(score)
    assert (normalized == 0.0).all()


def test_unified_score_average_basic():
    s1 = np.array([0.0, 1.0])
    s2 = np.array([1.0, 0.0])
    combined = unified_score_average([s1, s2])
    assert np.allclose(combined, [0.5, 0.5])


def test_unified_score_average_empty_raises():
    with pytest.raises(ValueError):
        unified_score_average([])


def test_unified_score_weighted_basic():
    s1 = np.array([0.0, 1.0])
    s2 = np.array([1.0, 0.0])
    combined = unified_score_weighted([s1, s2], weights=[3.0, 1.0])
    # peso 3:1 -> combinado deve puxar mais para s1
    assert combined[0] < combined[1]


def test_unified_score_weighted_mismatched_lengths_raises():
    with pytest.raises(ValueError):
        unified_score_weighted([np.array([1.0])], weights=[1.0, 2.0])


def test_unified_score_weighted_zero_sum_raises():
    with pytest.raises(ValueError):
        unified_score_weighted([np.array([1.0]), np.array([2.0])], weights=[0.0, 0.0])


def test_unified_score_end_to_end_real_data_breastw():
    """Teste de integracao real: combina Isolation Forest + Autoencoder +
    Benford (score por registro) no breastw, agora com as formulas de
    normalizacao ESPECIFICAS do TCC1 (nao mais min-max generico).

    ACHADO DOCUMENTADO (nao um requisito de desempenho): a media simples
    NAO supera necessariamente o melhor metodo individual quando um dos
    metodos ja e muito forte sozinho (confirmado tambem no MacrOData, com
    a estrategia de MAXIMO, e no k-fold CV completo -- ver
    results/results_kfold_comparacao.jsonl). Por isso este teste
    verifica que o mecanismo funciona corretamente (PR-AUC valido, sem
    erro), NAO que o combinado supera os individuais -- isso seria uma
    afirmacao empiricamente falsa."""
    bundle = load_adbench(FIXTURE_PATH)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(bundle.X_train)
    X_val_scaled = scaler.transform(bundle.X_val)
    X_test_scaled = scaler.transform(bundle.X_test)

    if_calib = calibrate_isolation_forest(
        bundle.X_train, bundle.X_val,
        param_grid={"n_estimators": [50, 100], "contamination": [0.01, 0.05]},
    )
    ae_calib = calibrate_autoencoder(
        X_train_scaled, X_val_scaled,
        param_grid={"hidden_cap": [8, 16], "dropout": [0.0, 0.1]},
        epochs=50, patience=8,
    )

    # --- Isolation Forest: formula fechada, sem calibracao extra ---
    if_test_scores = raw_suspicion_score(if_calib["model"], bundle.X_test)
    if_norm = normalize_isolation_forest(if_test_scores)

    # --- Autoencoder: sigmoide calibrada na validacao (score_ref = media
    # do erro em dados de TREINO, genuinos) ---
    ae_train_errors = reconstruction_error(ae_calib["model"], X_train_scaled)
    ae_val_errors = reconstruction_error(ae_calib["model"], X_val_scaled)
    ae_test_errors = reconstruction_error(ae_calib["model"], X_test_scaled)
    ae_ref = float(ae_train_errors.mean())
    k_ae = calibrar_k_sigmoide(ae_val_errors, score_ref=ae_ref)
    ae_norm = normalize_score_sigmoide(ae_test_errors, ae_ref, k_ae)

    # --- Benford (adaptacao por-registro, tratado como sigmoide -- ver
    # DESVIO DECLARADO no docstring do modulo) ---
    benford_train = benford_record_suspicion_score(bundle.X_train)
    benford_val = benford_record_suspicion_score(bundle.X_val)
    benford_test = benford_record_suspicion_score(bundle.X_test)
    benford_ref = float(benford_train.mean())
    k_benford = calibrar_k_sigmoide(benford_val, score_ref=benford_ref)
    benford_norm = normalize_score_sigmoide(benford_test, benford_ref, k_benford)

    combined = unified_score_average([if_norm, ae_norm, benford_norm])
    assert combined.min() >= 0.0 and combined.max() <= 100.0

    result = evaluate(bundle.y_test, combined, threshold=50.0)

    # o mecanismo deve funcionar e produzir um PR-AUC valido e razoavel
    # (nao necessariamente o melhor entre os individuais -- ver docstring)
    assert 0.0 <= result["pr_auc"] <= 1.0
    assert result["pr_auc"] > 0.7


def test_normalize_p_value_formula():
    p = np.array([0.0, 0.5, 1.0, 0.01])
    norm = normalize_p_value(p)
    assert np.allclose(norm, [100.0, 50.0, 0.0, 99.0])


def test_normalize_p_value_out_of_range_raises():
    with pytest.raises(ValueError):
        normalize_p_value(np.array([0.5, 1.5]))


def test_normalize_isolation_forest_formula():
    score = np.array([-1.0, 0.0, 1.0])
    norm = normalize_isolation_forest(score)
    assert np.allclose(norm, [0.0, 50.0, 100.0])


def test_normalize_isolation_forest_clips_fora_de_range():
    score = np.array([-2.0, 2.0])  # fora do teorico [-1,1]
    norm = normalize_isolation_forest(score)
    assert norm[0] == 0.0
    assert norm[1] == 100.0


def test_calibrar_k_sigmoide_e_normalize_score_sigmoide_valor_ref_da_50():
    score_val = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 10.0])
    ref = 2.0
    k = calibrar_k_sigmoide(score_val, score_ref=ref, percentil_referencia=95,
                             valor_alvo_no_percentil=90.0)
    # no proprio score_ref, a sigmoide DEVE valer exatamente 50 (por construcao)
    norm_no_ref = normalize_score_sigmoide(np.array([ref]), ref, k)
    assert norm_no_ref[0] == pytest.approx(50.0)


def test_calibrar_k_sigmoide_score_ref_maior_que_percentil_usa_fallback():
    """Quando o percentil da validacao cai abaixo de score_ref (amostra
    pequena/azar), a funcao NAO deve travar -- usa fallback k=1/desvio
    padrao, e o score_ref continua mapeando para exatamente 50."""
    score_val = np.array([1.0, 1.0, 1.0])
    k = calibrar_k_sigmoide(score_val, score_ref=5.0)  # ref > percentil da validacao
    assert k > 0
    norm_no_ref = normalize_score_sigmoide(np.array([5.0]), 5.0, k)
    assert norm_no_ref[0] == pytest.approx(50.0)


def test_calibrar_k_sigmoide_fallback_score_val_constante():
    score_val = np.array([2.0, 2.0, 2.0])
    k = calibrar_k_sigmoide(score_val, score_ref=5.0)
    assert k == 1.0  # desvio padrao zero -- fallback fixo


def test_calibrate_weights_real_data_breastw():
    """Teste de integracao real: gera a fatia de calibracao de 1 fold do
    breastw e calibra os pesos de IF/AE/Benford por regressao logistica
    L2 -- confere que os pesos sao nao-negativos e somam 1."""
    bundle = load_adbench(FIXTURE_PATH)
    y = bundle.y
    X = bundle.X

    folds = generate_kfold_semi_supervised(y, n_splits=10, random_state=42,
                                            incluir_calibracao=True)
    fold = folds[0]
    calib_idx = fold["calibracao_idx"]
    X_calib, y_calib = X[calib_idx], y[calib_idx]

    if_calib_model = calibrate_isolation_forest(
        X[fold["train_idx"]], X[fold["val_idx"]],
        param_grid={"n_estimators": [50], "contamination": [0.01]},
    )
    if_scores_calib = raw_suspicion_score(if_calib_model["model"], X_calib)
    if_norm_calib = normalize_isolation_forest(if_scores_calib)

    benford_scores_calib = benford_record_suspicion_score(X_calib)
    benford_ref = float(benford_record_suspicion_score(X[fold["train_idx"]]).mean())
    k_benford = calibrar_k_sigmoide(
        benford_record_suspicion_score(X[fold["val_idx"]]), score_ref=benford_ref,
    )
    benford_norm_calib = normalize_score_sigmoide(benford_scores_calib, benford_ref, k_benford)

    resultado = calibrate_weights(
        {"isolation_forest": if_norm_calib, "benford": benford_norm_calib},
        y_calib, l2_lambda=0.1,
    )

    assert set(resultado["pesos"].keys()) == {"isolation_forest", "benford"}
    assert all(w >= 0 for w in resultado["pesos"].values())
    assert sum(resultado["pesos"].values()) == pytest.approx(1.0)
    assert resultado["n_calibracao"] == len(y_calib)
    assert resultado["n_anomalias_calibracao"] > 0


def test_calibrate_weights_sem_duas_classes_raises():
    scores = {"a": np.array([10.0, 20.0, 30.0])}
    y_uma_classe = np.array([0, 0, 0])
    with pytest.raises(ValueError):
        calibrate_weights(scores, y_uma_classe)


# ---------------------------------------------------------------------------
# Ensemble supervisionado -- validado com dado real (breastw)
# ---------------------------------------------------------------------------

from fakenumdetect.pontuacao.ModuleScoreUnificado import (
    treinar_ensemble_logistico,
    treinar_ensemble_mlp,
    aplicar_ensemble,
)
from fakenumdetect.preprocessamento.ModuleDatasetBundle import generate_kfold_semi_supervised as _gen_kfold


def _preparar_fold_calibracao_teste_breastw():
    bundle = load_adbench(FIXTURE_PATH)
    y = bundle.y
    X = bundle.X
    folds = _gen_kfold(y, n_splits=10, random_state=42, incluir_calibracao=True)
    fold = folds[0]
    calib_idx, test_idx = fold["calibracao_idx"], fold["test_idx"]
    X_calib, y_calib = X[calib_idx], y[calib_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    if_calib_model = calibrate_isolation_forest(
        X[fold["train_idx"]], X[fold["val_idx"]],
        param_grid={"n_estimators": [50], "contamination": [0.01]},
    )
    if_norm_calib = normalize_isolation_forest(raw_suspicion_score(if_calib_model["model"], X_calib))
    if_norm_test = normalize_isolation_forest(raw_suspicion_score(if_calib_model["model"], X_test))

    benford_ref = float(benford_record_suspicion_score(X[fold["train_idx"]]).mean())
    k_benford = calibrar_k_sigmoide(benford_record_suspicion_score(X[fold["val_idx"]]), score_ref=benford_ref)
    benford_norm_calib = normalize_score_sigmoide(benford_record_suspicion_score(X_calib), benford_ref, k_benford)
    benford_norm_test = normalize_score_sigmoide(benford_record_suspicion_score(X_test), benford_ref, k_benford)

    norm_calib = {"isolation_forest": if_norm_calib, "benford": benford_norm_calib}
    norm_test = {"isolation_forest": if_norm_test, "benford": benford_norm_test}
    return norm_calib, y_calib, norm_test, y_test


def test_treinar_ensemble_logistico_real_data_breastw():
    norm_calib, y_calib, norm_test, y_test = _preparar_fold_calibracao_teste_breastw()
    modelo = treinar_ensemble_logistico(norm_calib, y_calib, l2_lambda=0.1)
    score_test = aplicar_ensemble(modelo, norm_test)

    assert score_test.min() >= 0.0 and score_test.max() <= 100.0
    assert len(score_test) == len(y_test)
    resultado = evaluate(y_test, score_test, threshold=50.0)
    assert 0.0 <= resultado["pr_auc"] <= 1.0


def test_treinar_ensemble_mlp_real_data_breastw():
    norm_calib, y_calib, norm_test, y_test = _preparar_fold_calibracao_teste_breastw()
    modelo = treinar_ensemble_mlp(norm_calib, y_calib, hidden_layer_sizes=(4,), alpha=0.1)
    score_test = aplicar_ensemble(modelo, norm_test)

    assert score_test.min() >= 0.0 and score_test.max() <= 100.0
    resultado = evaluate(y_test, score_test, threshold=50.0)
    assert 0.0 <= resultado["pr_auc"] <= 1.0


def test_treinar_ensemble_sem_duas_classes_raises():
    scores = {"a": np.array([10.0, 20.0, 30.0])}
    y_uma_classe = np.array([0, 0, 0])
    with pytest.raises(ValueError):
        treinar_ensemble_logistico(scores, y_uma_classe)
    with pytest.raises(ValueError):
        treinar_ensemble_mlp(scores, y_uma_classe)


def test_aplicar_ensemble_ordem_features_preservada():
    """Confere que aplicar_ensemble usa a MESMA ordem de colunas do treino,
    mesmo se o dict de scores novo tiver ordem de insercao diferente."""
    rng = np.random.default_rng(0)
    n = 60
    y = np.array([0] * 40 + [1] * 20)
    scores_calib = {
        "zebra": rng.uniform(0, 100, n),
        "alfa": np.concatenate([rng.uniform(0, 40, 40), rng.uniform(60, 100, 20)]),
    }
    modelo = treinar_ensemble_logistico(scores_calib, y, l2_lambda=0.1)
    assert modelo._fnd_ordem_features == ["alfa", "zebra"]  # ordem alfabetica

    # dict de teste com ordem de insercao DIFERENTE do dict de calibracao
    scores_test = {"zebra": rng.uniform(0, 100, 10), "alfa": rng.uniform(0, 100, 10)}
    score_out = aplicar_ensemble(modelo, scores_test)
    assert len(score_out) == 10


def test_aplicar_ensemble_falta_feature_raises():
    scores_calib = {"a": np.array([10.0, 90.0, 20.0, 80.0]), "b": np.array([15.0, 85.0, 25.0, 75.0])}
    y = np.array([0, 1, 0, 1])
    modelo = treinar_ensemble_logistico(scores_calib, y, l2_lambda=0.1)
    with pytest.raises(ValueError):
        aplicar_ensemble(modelo, {"a": np.array([50.0])})  # falta 'b'


# ---------------------------------------------------------------------------
# aplicabilidade_por_registro (TCC1: tecnica nao aplicavel sai do score)
# ---------------------------------------------------------------------------
from fakenumdetect.pontuacao.ModuleScoreUnificado import aplicabilidade_por_registro
from fakenumdetect.estatisticas.ModuleAnaliseColunas import benford_aplicavel


def test_aplicabilidade_breastw_benford_fora_dado_real():
    # notas de 1 a 10: nenhuma coluna cobre 2 ordens de grandeza
    X = np.load(os.path.join(os.path.dirname(__file__), "fixtures", "4_breastw.npz"))["X"]
    ap = aplicabilidade_por_registro(X)
    assert ap["isolation_forest"]["aplicavel"] and ap["autoencoder"]["aplicavel"]
    assert not ap["benford"]["aplicavel"] and ap["benford"]["colunas"] == []
    assert "ordens de grandeza" in ap["benford"]["motivo"]


def test_aplicabilidade_benford_so_nas_colunas_aplicaveis_dado_real():
    # AcademicAnomaly (sensores): so parte das colunas serve para Benford
    d = np.load(os.path.join(os.path.dirname(__file__), "fixtures", "AcademicAnomaly.npz"), allow_pickle=True)
    X = d["train"]
    ap = aplicabilidade_por_registro(X)
    esperado = [j for j in range(X.shape[1]) if benford_aplicavel(X[:, j])["aplicavel"]]
    assert ap["benford"]["colunas"] == esperado
    assert 0 < len(esperado) < X.shape[1]


def test_aplicabilidade_jarfraud_benford_em_todas_dado_real():
    X = np.load(os.path.join(os.path.dirname(__file__), "fixtures", "jarfraud_colunas_amostra.npz"))["X"]
    assert aplicabilidade_por_registro(X)["benford"]["colunas"] == list(range(X.shape[1]))


def test_aplicabilidade_autoencoder_exige_duas_colunas_e_minimo_de_registros():
    X = np.load(os.path.join(os.path.dirname(__file__), "fixtures", "jarfraud_colunas_amostra.npz"))["X"]
    uma = aplicabilidade_por_registro(X[:, :1])
    assert uma["isolation_forest"]["aplicavel"] and not uma["autoencoder"]["aplicavel"]
    assert "2 colunas" in uma["autoencoder"]["motivo"]
    poucos = aplicabilidade_por_registro(X[:10])
    assert not poucos["isolation_forest"]["aplicavel"] and not poucos["autoencoder"]["aplicavel"]
    assert "menos de 20 registros" in poucos["isolation_forest"]["motivo"]
    with pytest.raises(ValueError):
        aplicabilidade_por_registro(X[:, 0])
