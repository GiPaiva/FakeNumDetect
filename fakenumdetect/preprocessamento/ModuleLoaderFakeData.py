"""
ModuleLoaderFakeData.py

Loader para o dataset FakeData (Bradshaw & Payne, 2021) -- dados reais de
numero de copia genica (CNA) do CPTAC, com amostras fabricadas conhecidas
(geracao aleatoria, resampling ou imputacao).

Formato confirmado contra dado real (arquivo original do repositorio
oficial https://github.com/MSBradshaw/FakeData):
    CSV com uma coluna por gene (valores numericos de CNA) + uma coluna
    final 'labels' com valores 'real' ou 'phony'.

Convencao de label adotada (consistente com os demais loaders do projeto):
    y = 0  -> 'real' (inlier)
    y = 1  -> 'phony' (fabricado / anomalia)

Split: conforme definido na Fase 2, este dataset usa split simples 50/50
(sem validacao propria, por ser um dataset pequeno) -- reaproveitamos a
mesma logica de `split_normal_anomaly` com ratios=(0.5, 0.0, 0.5): metade
dos reais no treino, a outra metade dos reais + todos os fabricados no
teste.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from fakenumdetect.preprocessamento.ModuleDatasetBundle import (
    DatasetBundle,
    split_normal_anomaly,
)

LABEL_COLUMN = "labels"
FABRICATED_VALUE = "phony"


def load_fakedata(path: str, name: Optional[str] = None, ratios=(0.5, 0.0, 0.5),
                   random_state: int = 42, column_config: Optional[dict] = None) -> DatasetBundle:
    """Carrega um CSV no formato FakeData e devolve um DatasetBundle padronizado.

    Espera uma coluna 'labels' com valores 'real' ou 'phony'; todas as
    demais colunas sao tratadas como features numericas (valores de CNA).
    """
    df = pd.read_csv(path)

    if LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"Arquivo '{path}' nao esta no formato FakeData esperado "
            f"(falta a coluna '{LABEL_COLUMN}')."
        )

    y = (df[LABEL_COLUMN] == FABRICATED_VALUE).astype(int).to_numpy()
    feature_df = df.drop(columns=[LABEL_COLUMN])
    X = feature_df.to_numpy(dtype=float)
    feature_names = feature_df.columns.tolist()

    dataset_name = name or Path(path).stem

    train_idx, val_idx, test_idx = split_normal_anomaly(
        n_samples=len(y), y=y, ratios=ratios, random_state=random_state
    )

    return DatasetBundle(
        name=dataset_name,
        X=X,
        y=y,
        feature_names=feature_names,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        column_config=column_config,
    )