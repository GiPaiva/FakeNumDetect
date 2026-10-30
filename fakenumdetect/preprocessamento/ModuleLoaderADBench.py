"""
ModuleLoaderADBench.py

Loader para datasets no formato ADBench (.npz com chaves 'X' e 'y'),
convertendo para a interface comum `DatasetBundle`.

Formato confirmado contra dado real (ADBench, dataset '4_breastw.npz'):
    X: array (n_samples, n_features)
    y: array (n_samples,) com 0 = normal, 1 = anomalia
"""

from pathlib import Path
from typing import Optional

import numpy as np

from fakenumdetect.preprocessamento.ModuleDatasetBundle import (
    DatasetBundle,
    split_normal_anomaly,
)


def load_adbench(path: str, name: Optional[str] = None, ratios=(0.6, 0.2, 0.2),
                  random_state: int = 42, column_config: Optional[dict] = None) -> DatasetBundle:
    """Carrega um dataset ADBench (.npz) e devolve um DatasetBundle padronizado.

    O split segue a regra da Fase 2: treino e validacao com apenas
    inliers (y=0); teste com o restante dos inliers + todas as anomalias.
    """
    data = np.load(path, allow_pickle=True)

    if "X" not in data or "y" not in data:
        raise ValueError(
            f"Arquivo '{path}' nao esta no formato ADBench esperado (faltam chaves 'X'/'y')."
        )

    X = np.asarray(data["X"])
    y = np.asarray(data["y"]).astype(int)

    dataset_name = name or Path(path).stem
    feature_names = [f"f{i}" for i in range(X.shape[1])]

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