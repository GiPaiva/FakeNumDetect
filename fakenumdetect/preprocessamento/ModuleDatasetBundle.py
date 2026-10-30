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


def generate_kfold_semi_supervised(y: np.ndarray, n_splits: int = 10,
                                    val_fraction: float = 0.2,
                                    random_state: int = 42,
                                    incluir_calibracao: bool = False,
                                    calibracao_balanceada: bool = True) -> list:
    """Gera folds de validacao cruzada estratificada para deteccao de
    anomalia semi-supervisionada (IF/AE treinam SOMENTE em normais).

    Diferente do StratifiedKFold padrao do sklearn: aqui, para cada fold,
    a parte de TREINO e filtrada para conter so inliers (y=0), as
    anomalias do "resto" nunca entram no treino, so no teste do fold em
    que caem. Isso preserva a mesma regra ja usada em
    `split_normal_anomaly` (treino/validacao so com inliers), mas agora
    repetida k vezes com folds de teste diferentes, em vez de um unico
    split fixo.

    Cada fold da lista retornada e um dict com:
      - 'train_idx': indices (do array original) para treino (so inliers)
      - 'val_idx': indices para pseudo-validacao (so inliers, fatiados do
        proprio treino do fold via `split_train_for_pseudo_validation`)
      - 'test_idx': indices do fold de teste (inliers + anomalias que
        caíram nesse fold)

    Se `incluir_calibracao=True`, cada fold ganha tambem:
      - 'calibracao_idx': uma fatia ROTULADA (inliers + anomalias reais),
        tirada do "resto" do fold (nunca do proprio fold de teste), usada
        EXCLUSIVAMENTE para calibrar os pesos do score unificado (nunca
        para treinar IF/AE nem para decidir threshold). Resolve o
        bloqueio de que treino/validacao sao 100% inliers por desenho,
        antes desta opcao, as anomalias do "resto" de cada fold eram
        simplesmente descartadas (nunca apareciam em treino, validacao
        OU calibracao); agora elas viram a fonte de sinal rotulado da
        calibracao, sem nunca tocar no fold de teste (sem leakage).
        Se `calibracao_balanceada=True` (padrao), a parte de inliers da
        calibracao e amostrada para ter o MESMO tamanho da parte de
        anomalias (calibracao balanceada 1:1), mais estavel para a
        regressao logistica que ajusta os pesos. Datasets com poucas
        anomalias totais podem gerar fatias de calibracao pequenas;
        isso deve ser reportado, nao escondido.

    As anomalias sao distribuidas entre os k folds de teste via
    StratifiedKFold (proporcional, evitando fold sem nenhuma anomalia
    quando o total de anomalias >= n_splits). Datasets com poucas
    anomalias totais (ex.: FakeData) podem ter folds com poucas ou
    nenhuma anomalia, isso deve ser reportado, nao escondido.
    """
    from sklearn.model_selection import StratifiedKFold

    y = np.asarray(y)
    n_anomalias = int((y == 1).sum())
    if n_anomalias < n_splits:
        raise ValueError(
            f"Dataset tem so {n_anomalias} anomalias, menos que n_splits={n_splits}. "
            "StratifiedKFold nao consegue garantir 1+ anomalia por fold nesse caso, "
            "reduza n_splits ou documente a limitacao explicitamente."
        )

    all_idx = np.arange(len(y))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    rng_calibracao = np.random.default_rng(random_state)

    folds = []
    for fold_num, (resto_idx, test_idx) in enumerate(skf.split(all_idx, y)):
        resto_idx_real = all_idx[resto_idx]
        test_idx_real = all_idx[test_idx]
        resto_y = y[resto_idx_real]

        resto_normais_idx = resto_idx_real[resto_y == 0]
        resto_anomalias_idx = resto_idx_real[resto_y == 1]

        calibracao_idx = None
        if incluir_calibracao:
            calib_anomalias_idx = resto_anomalias_idx  # usa todas, antes eram descartadas

            if calibracao_balanceada:
                n_normais_calib = min(len(calib_anomalias_idx), len(resto_normais_idx))
            else:
                n_normais_calib = min(len(resto_anomalias_idx), len(resto_normais_idx))

            perm_normais = rng_calibracao.permutation(len(resto_normais_idx))
            calib_normais_idx = resto_normais_idx[perm_normais[:n_normais_calib]]
            treino_pool_idx = resto_normais_idx[perm_normais[n_normais_calib:]]

            calibracao_idx = np.concatenate([calib_normais_idx, calib_anomalias_idx])
        else:
            treino_pool_idx = resto_normais_idx

        train_sub_rel, pseudo_val_rel = split_train_for_pseudo_validation(
            len(treino_pool_idx), val_fraction=val_fraction,
            random_state=random_state + fold_num,  # varia por fold, mas reproduzivel
        )
        train_idx = treino_pool_idx[train_sub_rel]
        val_idx = treino_pool_idx[pseudo_val_rel]

        fold_dict = {
            "fold": fold_num,
            "train_idx": train_idx,
            "val_idx": val_idx,
            "test_idx": test_idx_real,
            "n_test": len(test_idx_real),
            "n_anomalias_test": int((y[test_idx_real] == 1).sum()),
        }
        if incluir_calibracao:
            fold_dict["calibracao_idx"] = calibracao_idx
            fold_dict["n_calibracao"] = len(calibracao_idx)
            fold_dict["n_anomalias_calibracao"] = int((y[calibracao_idx] == 1).sum())

        folds.append(fold_dict)

    return folds
