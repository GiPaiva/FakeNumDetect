import numpy as np
import pytest

from fakenumdetect.avaliacao.ModuleMetricas import evaluate, find_best_f1_threshold
from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.ml.ModuleIsolationForest import (
    build_isolation_forest,
    fit_isolation_forest,
    raw_suspicion_score,
)

import os

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "4_breastw.npz")


def test_evaluate_perfect_separation():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.1, 0.2, 0.15, 0.9, 0.95, 0.85])
    result = evaluate(y_true, y_score, threshold=0.5)
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1"] == 1.0
    assert result["pr_auc"] == 1.0
    assert result["mcc"] == 1.0
    assert result["specificity"] == 1.0


def test_prevalencia_e_fpr():
    # 6 registros, 2 fabricados -> prevalencia 1/3; 1 de 4 genuinos sinalizado -> FPR 1/4
    r = evaluate([0, 0, 0, 0, 1, 1], [0.1, 0.9, 0.2, 0.3, 0.8, 0.95], threshold=0.5)
    assert r["prevalence"] == pytest.approx(1 / 3)
    assert r["fpr"] == pytest.approx(0.25)
    assert r["fpr"] == pytest.approx(1 - r["specificity"])


def test_pr_auc_aleatorio_fica_perto_da_prevalencia_com_dado_real():
    """Por que a prevalencia acompanha o PR-AUC: notas sorteadas, sem
    relacao com o rotulo, tem PR-AUC proximo da prevalencia (breastw, 35%)."""
    y = load_adbench(os.path.join(os.path.dirname(__file__), "fixtures", "4_breastw.npz")).y
    rng = np.random.default_rng(42)
    pr = [evaluate(y, rng.random(len(y)), threshold=0.5)["pr_auc"] for _ in range(20)]
    assert np.mean(pr) == pytest.approx(np.mean(y == 1), abs=0.03)


def test_especificidade_conta_so_os_genuinos():
    # 4 genuinos, 1 sinalizado por engano -> especificidade 3/4; os 2 fabricados nao entram
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_score = np.array([0.1, 0.9, 0.2, 0.3, 0.8, 0.1])
    assert evaluate(y_true, y_score, threshold=0.5)["specificity"] == 0.75


def test_evaluate_worst_case_inverted_scores():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_score = np.array([0.9, 0.95, 0.85, 0.1, 0.2, 0.15])  # invertido
    result = evaluate(y_true, y_score, threshold=0.5)
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0


def test_evaluate_requires_both_classes():
    with pytest.raises(ValueError):
        evaluate(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))


def test_evaluate_without_threshold_finds_best_f1():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_score = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    result = evaluate(y_true, y_score, threshold=None)
    assert result["threshold_source"].startswith("otimizado")
    assert result["f1"] > 0.9  # separacao quase perfeita, deveria achar bom threshold


def test_find_best_f1_threshold_returns_reasonable_value():
    y_true = np.array([0, 0, 0, 1, 1])
    y_score = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    threshold, best_f1 = find_best_f1_threshold(y_true, y_score)
    assert 0.3 <= threshold <= 0.8
    assert best_f1 == pytest.approx(1.0)


def test_evaluate_pr_auc_random_scores_near_baseline():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=1000)
    y_score = rng.random(1000)  # score aleatorio, sem relacao com y_true
    result = evaluate(y_true, y_score, threshold=0.5)
    baseline = y_true.mean()  # PR-AUC de um classificador aleatorio ~ proporcao de positivos
    assert abs(result["pr_auc"] - baseline) < 0.1


def test_evaluate_end_to_end_with_real_data_and_isolation_forest():
    """Teste de integracao: loader real (breastw) + Isolation Forest + avaliacao,
    fechando o pipeline completo definido na Fase 2."""
    bundle = load_adbench(FIXTURE_PATH)

    model = build_isolation_forest(contamination=0.1, random_state=42)
    fit_isolation_forest(model, bundle.X_train)

    val_scores = raw_suspicion_score(model, bundle.X_val)
    threshold = float(np.percentile(val_scores, 95))  # threshold decidido SO na validacao

    test_scores = raw_suspicion_score(model, bundle.X_test)
    result = evaluate(bundle.y_test, test_scores, threshold=threshold)

    # breastw e um dataset "facil" para deteccao de anomalia; espera-se bom desempenho
    assert result["f1"] > 0.8
    assert result["pr_auc"] > 0.9
    assert result["threshold_source"] == "fornecido"

def test_append_result_to_jsonl_acumula_linhas(tmp_path):
    # funcao que grava TODOS os resultados dos experimentos: cria a pasta,
    # acrescenta (nunca sobrescreve), preserva acentos e poe timestamp
    import json
    from fakenumdetect.avaliacao.ModuleMetricas import append_result_to_jsonl
    caminho = tmp_path / "sub" / "resultados.jsonl"
    append_result_to_jsonl(str(caminho), {"dataset": "breastw", "f1": 0.9})
    append_result_to_jsonl(str(caminho), {"dataset": "fabricação", "timestamp": "fixo"})
    linhas = caminho.read_text(encoding="utf-8").splitlines()
    assert len(linhas) == 2
    r1, r2 = json.loads(linhas[0]), json.loads(linhas[1])
    assert r1["f1"] == 0.9 and "timestamp" in r1
    assert r2["timestamp"] == "fixo"  # nao sobrescreve timestamp informado
    assert "fabricação" in linhas[1]  # ensure_ascii=False


def test_append_result_to_jsonl_nao_altera_o_dict_original(tmp_path):
    from fakenumdetect.avaliacao.ModuleMetricas import append_result_to_jsonl
    registro = {"a": 1}
    append_result_to_jsonl(str(tmp_path / "r.jsonl"), registro)
    assert registro == {"a": 1}
