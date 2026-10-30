import numpy as np
import pytest

from fakenumdetect.avaliacao.ModuleCorrecaoMultipla import corrigir_pvalores

# exemplo calculado a mao (ordem proposital fora de ordem):
# ordenados: 0.005, 0.01, 0.03, 0.04 ; k = 4
# BH: p_(i) * k / i = 0.02, 0.02, 0.04, 0.04 (ja monotono)
# Bonferroni: p * 4 = 0.04, 0.16, 0.12, 0.02
PVALORES = [0.01, 0.04, 0.03, 0.005]


def test_bh_bate_com_calculo_manual():
    r = corrigir_pvalores(PVALORES, metodo="bh", alpha=0.05)
    np.testing.assert_allclose(r["p_ajustado"], [0.02, 0.04, 0.04, 0.02])
    assert r["rejeitado"].tolist() == [True, True, True, True]


def test_bonferroni_bate_com_calculo_manual():
    r = corrigir_pvalores(PVALORES, metodo="bonferroni", alpha=0.05)
    np.testing.assert_allclose(r["p_ajustado"], [0.04, 0.16, 0.12, 0.02])
    assert r["rejeitado"].tolist() == [True, False, False, True]


def test_bonferroni_mais_conservador_que_bh_que_e_mais_que_nenhuma():
    # propriedade geral: nenhuma <= BH <= Bonferroni (p ajustado), para os mesmos p
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 0.2, size=50)
    nenhuma = corrigir_pvalores(p, "nenhuma")["p_ajustado"]
    bh = corrigir_pvalores(p, "bh")["p_ajustado"]
    bonf = corrigir_pvalores(p, "bonferroni")["p_ajustado"]
    assert np.all(nenhuma <= bh + 1e-12)
    assert np.all(bh <= bonf + 1e-12)


def test_bonferroni_limitado_a_um():
    r = corrigir_pvalores([0.5, 0.9], metodo="bonferroni")
    assert np.all(r["p_ajustado"] <= 1.0)


def test_lista_vazia_nao_e_erro():
    r = corrigir_pvalores([], metodo="bh")
    assert r["n_testes"] == 0
    assert len(r["p_ajustado"]) == 0 and len(r["rejeitado"]) == 0


@pytest.mark.parametrize("entrada", [[0.1, 1.5], [-0.1], [float("nan")]])
def test_pvalor_invalido_rejeitado(entrada):
    with pytest.raises(ValueError):
        corrigir_pvalores(entrada)


def test_metodo_e_alpha_invalidos():
    with pytest.raises(ValueError):
        corrigir_pvalores([0.1], metodo="holm")
    with pytest.raises(ValueError):
        corrigir_pvalores([0.1], alpha=1.5)
