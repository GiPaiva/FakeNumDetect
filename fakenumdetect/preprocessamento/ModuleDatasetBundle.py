"""
ModuleDatasetBundle.py

Interface comum para todos os datasets do projeto (ADBench, MacrOData,
FakeData, JarFraud). Qualquer loader (`load_adbench`, `load_macrodata`,
etc.) deve devolver um `DatasetBundle`, para que os modulos estatisticos
e de ML consumam qualquer fonte de dados da mesma forma.

Tambem inclui `split_normal_anomaly`, a funcao de split padrao definida
na Fase 2 do projeto: treino e validacao contem SOMENTE inliers (normais);
o teste recebe o restante dos inliers MAIS todas as anomalias. Isso segue
a convencao de deteccao de anomalia nao-supervisionada (Isolation Forest
e Autoencoder devem treinar apenas com dados normais).
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class DatasetBundle:
    """Representacao padronizada de um dataset, independente da fonte."""

    name: str
    X: np.ndarray
    y: Optional[np.ndarray]
    feature_names: list
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    raw_records: Optional[list] = None
    column_config: Optional[dict] = field(default=None)

    def __post_init__(self):
        if self.y is not None and len(self.X) != len(self.y):
            raise ValueError(
                f"X e y tem tamanhos diferentes: {len(self.X)} vs {len(self.y)}"
            )

    @property
    def X_train(self) -> np.ndarray:
        return self.X[self.train_idx]

    @property
    def X_val(self) -> np.ndarray:
        return self.X[self.val_idx]

    @property
    def X_test(self) -> np.ndarray:
        return self.X[self.test_idx]

    @property
    def y_train(self) -> Optional[np.ndarray]:
        return self.y[self.train_idx] if self.y is not None else None

    @property
    def y_val(self) -> Optional[np.ndarray]:
        return self.y[self.val_idx] if self.y is not None else None

    @property
    def y_test(self) -> Optional[np.ndarray]:
        return self.y[self.test_idx] if self.y is not None else None


def split_normal_anomaly(n_samples: int, y: Optional[np.ndarray] = None,
                          ratios=(0.6, 0.2, 0.2), random_state: int = 42):
    """Split 60/20/20 (customizavel) respeitando a regra:
    treino e validacao so tem inliers; teste recebe o restante dos
    inliers + TODAS as anomalias.

    Se y for None (dataset sem label conhecido), faz um split aleatorio
    simples nas tres partes, sem distincao de inlier/anomalia.
    """
    if not np.isclose(sum(ratios), 1.0, atol=1e-6):
        raise ValueError(f"Os ratios devem somar 1.0, recebido: {ratios} (soma={sum(ratios)})")

    rng = np.random.default_rng(random_state)
    all_idx = np.arange(n_samples)

    if y is None:
        shuffled = rng.permutation(all_idx)
        n_train = int(round(ratios[0] * n_samples))
        n_val = int(round(ratios[1] * n_samples))
        train_idx = shuffled[:n_train]
        val_idx = shuffled[n_train:n_train + n_val]
        test_idx = shuffled[n_train + n_val:]
        return train_idx, val_idx, test_idx

    inlier_idx = all_idx[y == 0]
    anomaly_idx = all_idx[y == 1]

    shuffled_inliers = rng.permutation(inlier_idx)
    n_inliers = len(shuffled_inliers)
    n_train = int(round(ratios[0] * n_inliers))
    n_val = int(round(ratios[1] * n_inliers))

    train_idx = shuffled_inliers[:n_train]
    val_idx = shuffled_inliers[n_train:n_train + n_val]
    remaining_inliers = shuffled_inliers[n_train + n_val:]
    test_idx = np.concatenate([remaining_inliers, anomaly_idx])
    test_idx = rng.permutation(test_idx)

    return train_idx, val_idx, test_idx


def split_train_for_pseudo_validation(n_train: int, val_fraction: float = 0.2,
                                       random_state: int = 42):
    """Divide um conjunto de treino (100% inliers) em treino-reduzido +
    pseudo-validacao, para datasets que nao fornecem split de validacao
    proprio (ex.: MacrOData, ver aviso em ModuleLoaderMacrOData.py).

    Retorna indices RELATIVOS ao array de treino original (nao ao dataset
    inteiro), quem chama deve indexar X_train com esses indices.

    IMPORTANTE: isso NUNCA deve ser usado no lugar do teste real. E so
    para ter alguma base de calibracao/threshold sem tocar no teste.
    """
    if not (0 < val_fraction < 1):
        raise ValueError(f"val_fraction deve estar entre 0 e 1, recebido: {val_fraction}")

    rng = np.random.default_rng(random_state)
    idx = rng.permutation(n_train)
    n_val = int(round(val_fraction * n_train))
    pseudo_val_idx = idx[:n_val]
    train_sub_idx = idx[n_val:]
    return train_sub_idx, pseudo_val_idx