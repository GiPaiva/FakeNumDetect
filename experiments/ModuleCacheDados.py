"""
Download verificado dos dados externos usados nos experimentos.

O FakeData e o JarFraud são baixados do GitHub para a pasta temporária do
sistema e reaproveitados nas execuções seguintes. Antes de reaproveitar,
o arquivo é conferido pelo SHA-256: um download interrompido (arquivo pela
metade) ou uma mudança no arquivo de origem deixariam o experimento rodar
com outro dado, sem aviso.

Regras:
- arquivo em cache com o SHA-256 esperado: reaproveitado;
- ausente ou diferente: baixado de novo para um arquivo provisório, que só
  substitui o definitivo se o SHA-256 conferir; se não conferir, o script
  para com ValueError (o arquivo de origem mudou);
- JarFraud limpo (sem as linhas com NaN nas features): é derivado do bruto
  verificado; se estiver ausente ou diferente, é regerado, sem erro, porque
  outra versão do pandas pode gravar o mesmo dado com outros bytes.

Os SHA-256 esperados são os dos arquivos que geraram os resultados em
results/.
"""

import hashlib
import os
import tempfile
import urllib.request

import pandas as pd

PASTA = tempfile.gettempdir()

FAKEDATA_URL = (
    "https://raw.githubusercontent.com/MSBradshaw/FakeData/master/"
    "Data/Random-Data-Set/CNA-100/test_cna_random1.csv"
)
FAKEDATA_PATH = os.path.join(PASTA, "fakedata_real_experiment.csv")
FAKEDATA_SHA256 = "d6281e14a40ac7d6a316d8648ca3caa169102086a7fada6a9c54f0f6472de53a"

JARFRAUD_URL = "https://raw.githubusercontent.com/JarFraud/FraudDetection/master/data_FraudDetection_JAR2020.csv"
JARFRAUD_PATH = os.path.join(PASTA, "jarfraud_full_experiment.csv")
JARFRAUD_SHA256 = "ed4cefd9db2a23d0a13911d9f482fc755d3dcf6c9be0bc051af95ddcae5b286f"
JARFRAUD_LIMPO_PATH = os.path.join(PASTA, "jarfraud_full_experiment_clean.csv")
JARFRAUD_LIMPO_SHA256 = "489ded536ceba79ebae92e81b68c2250c43dd5c07ff1cf5cfce9f43f74bbac1e"
JARFRAUD_NAO_FEATURES = ("fyear", "gvkey", "p_aaer", "misstate")


def sha256_arquivo(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def obter_arquivo(url, caminho, sha256_esperado):
    """Devolve o caminho do arquivo em cache, baixando-o se faltar ou não conferir."""
    if os.path.exists(caminho):
        if sha256_arquivo(caminho) == sha256_esperado:
            return caminho
        print(f"{caminho} nao confere com o SHA-256 esperado; baixando de novo")
    provisorio = caminho + ".part"
    print(f"Baixando {url} ...")
    urllib.request.urlretrieve(url, provisorio)
    obtido = sha256_arquivo(provisorio)
    if obtido != sha256_esperado:
        os.remove(provisorio)
        raise ValueError(
            f"O arquivo baixado de {url} tem SHA-256 {obtido}, diferente do "
            f"esperado {sha256_esperado}: o arquivo de origem mudou ou o "
            "download foi corrompido. Os resultados em results/ foram gerados "
            "com a versao esperada."
        )
    os.replace(provisorio, caminho)
    return caminho


def obter_fakedata():
    return obter_arquivo(FAKEDATA_URL, FAKEDATA_PATH, FAKEDATA_SHA256)


def limpar_jarfraud(caminho_bruto, caminho_limpo):
    """Remove as linhas com NaN em alguma feature e grava o CSV limpo."""
    df = pd.read_csv(caminho_bruto)
    feature_cols = [c for c in df.columns if c not in JARFRAUD_NAO_FEATURES]
    antes = len(df)
    df = df.dropna(subset=feature_cols)
    print(f"Removidas {antes - len(df)} linhas com NaN ({(antes - len(df)) / antes:.1%})")
    provisorio = caminho_limpo + ".part"
    df.to_csv(provisorio, index=False)
    os.replace(provisorio, caminho_limpo)
    return caminho_limpo


def obter_jarfraud_limpo():
    if os.path.exists(JARFRAUD_LIMPO_PATH) and sha256_arquivo(JARFRAUD_LIMPO_PATH) == JARFRAUD_LIMPO_SHA256:
        return JARFRAUD_LIMPO_PATH
    bruto = obter_arquivo(JARFRAUD_URL, JARFRAUD_PATH, JARFRAUD_SHA256)
    return limpar_jarfraud(bruto, JARFRAUD_LIMPO_PATH)
