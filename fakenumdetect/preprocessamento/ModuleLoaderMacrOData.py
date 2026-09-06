"""
ModuleLoaderMacrOData.py

Loader para datasets no formato MacrOData (OddBench/OvRBench/SynBench),
convertendo para a interface comum `DatasetBundle`.

Formato confirmado contra dado real (MacrOData, dataset 'AcademicAnomaly.npz',
enviado pelo usuario): o .npz ja vem com o split padronizado do proprio
benchmark, DIFERENTE do ADBench:
    train:        (n_train, n_features) float64 -- SOMENTE inliers
    train_labels: (n_train,) int64 -- confirmado: sempre 0
    test:         (n_test, n_features) float64 -- inliers + anomalias
    test_labels:  (n_test,) int64 -- 0 (inlier) ou 1 (anomalia)
    feature_names: (n_features,) -- nomes das colunas

IMPORTANTE - sem split de validacao proprio:
Ao contrario do ADBench (onde criamos treino/val/teste via
`split_normal_anomaly`), o MacrOData fornece SOMENTE treino/teste, um
unico split fixo por dataset (conforme o paper: 50% dos inliers no
treino, os outros 50% + todas as anomalias no teste). Nao ha dado de
validacao proprio do benchmark.

Por isso, aqui `val_idx` fica VAZIO por padrao. Para escolher hiperparametros/
threshold sem usar o teste (evitando leakage), sera necessario extrair uma
fatia do proprio treino como pseudo-validacao (k-fold ou hold-out interno)
na hora de calibrar os modelos -- isso fica para a etapa de calibracao,
nao e feito aqui no loader.
"""

from pathlib import Path
from typing import Optional

import numpy as np

from fakenumdetect.preprocessamento.ModuleDatasetBundle import DatasetBundle

REQUIRED_KEYS = {"train", "train_labels", "test", "test_labels"}


def load_macrodata(path: str, name: Optional[str] = None,
                    column_config: Optional[dict] = None) -> DatasetBundle:
    """Carrega um dataset MacrOData (.npz) e devolve um DatasetBundle padronizado.

    Usa o split ja embutido no arquivo (treino = so inliers, teste = resto
    dos inliers + todas as anomalias). `val_idx` fica vazio -- ver aviso
    no topo do modulo.
    """
    data = np.load(path, allow_pickle=True)

    missing = REQUIRED_KEYS - set(data.keys())
    if missing:
        raise ValueError(
            f"Arquivo '{path}' nao esta no formato MacrOData esperado "
            f"(faltam chaves: {missing})."
        )

    X_train = np.asarray(data["train"])
    y_train = np.asarray(data["train_labels"]).astype(int)
    X_test = np.asarray(data["test"])
    y_test = np.asarray(data["test_labels"]).astype(int)

    X = np.concatenate([X_train, X_test], axis=0)
    y = np.concatenate([y_train, y_test], axis=0)

    train_idx = np.arange(len(X_train))
    val_idx = np.array([], dtype=int)  # MacrOData nao fornece split de validacao proprio
    test_idx = np.arange(len(X_train), len(X_train) + len(X_test))

    if "feature_names" in data:
        feature_names = [str(f) for f in data["feature_names"]]
    else:
        feature_names = [f"f{i}" for i in range(X.shape[1])]

    dataset_name = name or Path(path).stem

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