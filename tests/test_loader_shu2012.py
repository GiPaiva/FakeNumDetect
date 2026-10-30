import os

import numpy as np
import pandas as pd
import pytest

from fakenumdetect.preprocessamento.ModuleLoaderShu2012 import ODOMETROS, colunas_com_verdade, load_shu2012

# 400 linhas reais do arquivo do Data Colada #98 (200 Calibri + 200 Cambria)
FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures", "shu2012_amostra.xlsx")


@pytest.fixture(scope="module")
def bundle():
    return load_shu2012(FIXTURE_PATH)


def _termina_0_ou_5(v):
    return float(np.mean(v % 5 == 0))


def test_formato_e_rotulos(bundle):
    assert bundle.X.shape == (400, 8)
    assert bundle.feature_names == ODOMETROS
    assert (bundle.y == 0).sum() == 200 and (bundle.y == 1).sum() == 200
    assert bundle.name == "shu2012_amostra"
    assert "font" not in bundle.feature_names  # a fonte e so o rotulo


def test_rotulo_segue_a_fonte_do_arquivo(bundle):
    df = pd.read_excel(FIXTURE_PATH, engine="openpyxl")
    np.testing.assert_array_equal(bundle.y, (df["font"] == "Cambria").astype(int).to_numpy())


def test_carros_ausentes_viram_nan(bundle):
    df = pd.read_excel(FIXTURE_PATH, engine="openpyxl")
    n_carros_informados = np.isfinite(bundle.X).sum(axis=1) // 2  # baseline + update por carro
    np.testing.assert_array_equal(n_carros_informados, df["car_count"].to_numpy())


def test_split_sem_fabricado_no_treino_e_validacao(bundle):
    assert bundle.y_train.sum() == 0 and bundle.y_val.sum() == 0
    assert bundle.y_test.sum() == 200
    assert len(set(bundle.train_idx) | set(bundle.val_idx) | set(bundle.test_idx)) == 400


def test_colunas_selecionadas(bundle):
    b = load_shu2012(FIXTURE_PATH, colunas=["baseline_car1", "update_car1"])
    assert b.X.shape == (400, 2) and np.isfinite(b.X).all()  # carro 1 nunca vazio


def test_colunas_com_verdade(bundle):
    cols = colunas_com_verdade(bundle)
    assert len(cols) == 16
    genuinas = [c for c in cols if not c["fabricada"]]
    assert [c["nome"] for c in genuinas] == [f"baseline_car{i} (Calibri)" for i in range(1, 5)]
    por_nome = {c["nome"]: c for c in cols}
    assert len(por_nome["baseline_car1 (Calibri)"]["valores"]) == 200
    assert len(por_nome["update_car1"]["valores"]) == 400
    for c in cols:
        assert np.isfinite(c["valores"]).all()
        if c["nome"].startswith("milhas"):
            assert c["valores"].min() >= 0 and c["valores"].max() <= 50000  # uniforme(0, 50000)


def test_arredondamento_humano_so_no_baseline_genuino(bundle):
    # achado do Data Colada, conferido na amostra real: quem declara
    # arredonda (excesso de finais 0/5); os valores fabricados nao
    por_nome = {c["nome"]: c["valores"] for c in colunas_com_verdade(bundle)}
    assert _termina_0_ou_5(por_nome["baseline_car1 (Calibri)"]) > 0.35
    assert _termina_0_ou_5(por_nome["baseline_car1 (Cambria)"]) < 0.30
    assert _termina_0_ou_5(por_nome["update_car1"]) < 0.30


def test_colunas_com_verdade_exige_os_hodometros():
    b = load_shu2012(FIXTURE_PATH, colunas=["baseline_car1", "update_car1"])
    with pytest.raises(ValueError):
        colunas_com_verdade(b)


def test_erros_de_formato(tmp_path):
    df = pd.read_excel(FIXTURE_PATH, engine="openpyxl")
    sem_fonte = tmp_path / "sem_fonte.xlsx"
    df.drop(columns=["font"]).to_excel(sem_fonte, index=False)
    with pytest.raises(ValueError):
        load_shu2012(str(sem_fonte))
    fonte_estranha = tmp_path / "fonte_estranha.xlsx"
    df.assign(font=df["font"].replace({"Cambria": "Arial"})).to_excel(fonte_estranha, index=False)
    with pytest.raises(ValueError):
        load_shu2012(str(fonte_estranha))
    with pytest.raises(ValueError):
        load_shu2012(FIXTURE_PATH, colunas=["baseline_car9"])
