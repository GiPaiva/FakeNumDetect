"""Testes do download verificado dos experimentos (experiments/ModuleCacheDados.py).

O "servidor" é um arquivo local acessado por URL file://, para os testes não
dependerem da internet.
"""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))

import ModuleCacheDados as cache  # noqa: E402

CONTEUDO = b"a,b\n1,2\n3,4\n"
SHA = hashlib.sha256(CONTEUDO).hexdigest()


def _origem(tmp_path, conteudo=CONTEUDO):
    p = tmp_path / "origem.csv"
    p.write_bytes(conteudo)
    return p.as_uri()


def test_reaproveita_cache_que_confere_sem_baixar(tmp_path):
    destino = tmp_path / "cache.csv"
    destino.write_bytes(CONTEUDO)
    url_inexistente = (tmp_path / "nao_existe.csv").as_uri()
    assert cache.obter_arquivo(url_inexistente, str(destino), SHA) == str(destino)
    assert destino.read_bytes() == CONTEUDO


def test_baixa_quando_cache_ausente(tmp_path):
    destino = tmp_path / "cache.csv"
    cache.obter_arquivo(_origem(tmp_path), str(destino), SHA)
    assert destino.read_bytes() == CONTEUDO
    assert not Path(str(destino) + ".part").exists()


def test_baixa_de_novo_quando_cache_corrompido(tmp_path):
    destino = tmp_path / "cache.csv"
    destino.write_bytes(CONTEUDO[:5])  # download interrompido pela metade
    cache.obter_arquivo(_origem(tmp_path), str(destino), SHA)
    assert destino.read_bytes() == CONTEUDO


def test_erro_quando_origem_mudou_e_nao_grava_nada(tmp_path):
    destino = tmp_path / "cache.csv"
    url = _origem(tmp_path, CONTEUDO + b"5,6\n")
    with pytest.raises(ValueError, match="SHA-256"):
        cache.obter_arquivo(url, str(destino), SHA)
    assert not destino.exists()
    assert not Path(str(destino) + ".part").exists()


def test_limpar_jarfraud_remove_so_linhas_com_nan_nas_features(tmp_path):
    bruto = tmp_path / "bruto.csv"
    pd.DataFrame({
        "fyear": [1990, 1991, 1992],
        "gvkey": [1, 2, 3],
        "p_aaer": [np.nan, np.nan, 7.0],   # NaN fora das features: fica
        "misstate": [0, 0, 1],
        "at": [1.0, np.nan, 3.0],          # NaN numa feature: sai
        "lt": [4.0, 5.0, 6.0],
    }).to_csv(bruto, index=False)
    limpo = tmp_path / "limpo.csv"
    cache.limpar_jarfraud(str(bruto), str(limpo))
    df = pd.read_csv(limpo)
    assert df["gvkey"].tolist() == [1, 3]


def test_arquivos_reais_em_cache_conferem_com_os_resultados():
    # dado real: se o FakeData e o JarFraud já estão em cache, o SHA-256
    # confere com o dos arquivos que geraram results/
    pares = [(cache.FAKEDATA_PATH, cache.FAKEDATA_SHA256),
             (cache.JARFRAUD_PATH, cache.JARFRAUD_SHA256)]
    presentes = [(p, s) for p, s in pares if os.path.exists(p)]
    if not presentes:
        pytest.skip("arquivos reais nao estao em cache")
    for caminho, sha in presentes:
        assert cache.sha256_arquivo(caminho) == sha
