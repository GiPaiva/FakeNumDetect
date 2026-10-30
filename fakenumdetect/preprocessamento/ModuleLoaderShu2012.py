"""
ModuleLoaderShu2012.py

Loader para os dados do seguro de automoveis do Study 3 de Shu, Mazar,
Gino, Ariely e Bazerman (2012, PNAS), artigo retratado em 2021 depois que
Simonsohn, Simmons e Nelson (Data Colada #98) mostraram que os dados eram
fabricados. Arquivo usado: `DrivingdataAll with font.xlsx`, do
ResearchBox #336 (https://researchbox.org/336), licenca CC BY 4.0.

Formato confirmado contra o arquivo real: uma planilha, 13.488 clientes,
colunas `condition`, `id`, `font`, `baseline_car1..4`, `update_car1..4`
(hodometro no inicio e no fim, ate 4 carros; carros ausentes ficam vazios),
medias derivadas e indicadores de carro.

Rotulo por REGISTRO (convencao do projeto):
    y = 0 -> fonte Calibri (registro original)
    y = 1 -> fonte Cambria (copia de um registro Calibri com ruido
             uniforme de 0 a 1.000 milhas somado ao baseline)
A fonte e metadado de formatacao do Excel, nunca uma feature: a
biblioteca ve apenas os numeros, como seria na pratica.

Verdade por COLUNA (Data Colada #98), usada por `colunas_com_verdade`:
  - baseline dos registros Calibri: genuino (declarado por pessoas, com
    arredondamento humano);
  - baseline dos registros Cambria: fabricado (copia + ruido);
  - update de TODOS os registros: fabricado (baseline + uniforme de 0 a
    50.000 milhas), logo as milhas rodadas (update - baseline) tambem.
Ressalva: os rotulos vem de inferencia forense confirmada pela retratacao,
nao de uma lista oficial dos valores fabricados.
"""

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from fakenumdetect.preprocessamento.ModuleDatasetBundle import DatasetBundle, split_normal_anomaly

LABEL_COLUMN = "font"
FONTE_ORIGINAL = "Calibri"
FONTE_FABRICADA = "Cambria"
N_CARROS = 4
ODOMETROS = [f"{tipo}_car{i}" for i in range(1, N_CARROS + 1) for tipo in ("baseline", "update")]


def load_shu2012(path: str, name: Optional[str] = None, colunas: Sequence[str] = ODOMETROS,
                 ratios=(0.6, 0.2, 0.2), random_state: int = 42,
                 column_config: Optional[dict] = None) -> DatasetBundle:
    """Carrega o xlsx do seguro e devolve um DatasetBundle padronizado.

    `colunas`: features numericas (padrao: os 8 hodometros). Carros
    ausentes viram NaN; quem usar Isolation Forest ou Autoencoder deve
    escolher colunas sem vazios (ex.: so o carro 1).
    """
    df = pd.read_excel(path, engine="openpyxl")
    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"Arquivo '{path}' nao tem a coluna '{LABEL_COLUMN}' do Data Colada.")
    fontes = set(df[LABEL_COLUMN].dropna().unique())
    if not fontes <= {FONTE_ORIGINAL, FONTE_FABRICADA} or df[LABEL_COLUMN].isna().any():
        raise ValueError(f"Valores inesperados na coluna '{LABEL_COLUMN}': {sorted(map(str, fontes))}")
    faltando = [c for c in colunas if c not in df.columns]
    if faltando:
        raise ValueError(f"Colunas ausentes no arquivo: {faltando}")

    y = (df[LABEL_COLUMN] == FONTE_FABRICADA).astype(int).to_numpy()
    X = df[list(colunas)].to_numpy(dtype=float)
    train_idx, val_idx, test_idx = split_normal_anomaly(n_samples=len(y), y=y, ratios=ratios,
                                                        random_state=random_state)
    return DatasetBundle(name=name or Path(path).stem, X=X, y=y, feature_names=list(colunas),
                         train_idx=train_idx, val_idx=val_idx, test_idx=test_idx,
                         column_config=column_config)


def colunas_com_verdade(bundle: DatasetBundle) -> list:
    """Monta as colunas com verdade conhecida (ver docstring do modulo),
    para validar a analise por coluna com fabricacao real.

    Retorna lista de dicts com 'nome', 'valores' (sem NaN), 'fabricada'
    (bool) e 'origem' (descricao). Exige os 8 hodometros no bundle.
    """
    faltando = [c for c in ODOMETROS if c not in bundle.feature_names]
    if faltando:
        raise ValueError(f"O bundle precisa dos 8 hodometros; faltam: {faltando}")
    col = {n: bundle.X[:, j] for j, n in enumerate(bundle.feature_names)}
    original = bundle.y == 0

    def _sem_nan(v):
        return v[np.isfinite(v)]

    saida = []
    for i in range(1, N_CARROS + 1):
        base, upd = col[f"baseline_car{i}"], col[f"update_car{i}"]
        saida += [
            {"nome": f"baseline_car{i} ({FONTE_ORIGINAL})", "valores": _sem_nan(base[original]),
             "fabricada": False, "origem": "declarado por clientes"},
            {"nome": f"baseline_car{i} ({FONTE_FABRICADA})", "valores": _sem_nan(base[~original]),
             "fabricada": True, "origem": "copia do Calibri + uniforme(0, 1000)"},
            {"nome": f"update_car{i}", "valores": _sem_nan(upd),
             "fabricada": True, "origem": "baseline + uniforme(0, 50000)"},
            {"nome": f"milhas_car{i}", "valores": _sem_nan(upd - base),
             "fabricada": True, "origem": "update - baseline, uniforme(0, 50000)"},
        ]
    return saida
