"""
ModuleIsolationForest.py

Deteccao de anomalias em dados numericos via Isolation Forest.

Escopo desta etapa: ESQUELETO da integracao com o Isolation Forest do
scikit-learn (treino, predicao de rotulos e calculo de score de
suspeicao).

Referencia:
    LIU, F. T.; TING, K. M.; ZHOU, Z.-H. Isolation Forest. In: IEEE
    International Conference on Data Mining, 2008.
"""

import numpy as np
import itertools
from sklearn.ensemble import IsolationForest


def build_isolation_forest(n_estimators: int = 100, contamination="auto",
                             random_state: int = 42, **kwargs) -> IsolationForest:
    """Cria uma instancia do Isolation Forest (ainda nao treinada).

    Parametros default sao os do scikit-learn; para calibrar contamination/
    n_estimators empiricamente.
    """
    return IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        **kwargs,
    )


def _as_2d(X) -> np.ndarray:
    X = np.asarray(X)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return X


def fit_isolation_forest(model: IsolationForest, X) -> IsolationForest:
    """Treina o modelo sobre o conjunto de dados X (n_samples, n_features)."""
    model.fit(_as_2d(X))
    return model


def predict_anomaly_labels(model: IsolationForest, X) -> np.ndarray:
    """Retorna rotulos no padrao scikit-learn: -1 = anomalia, 1 = normal."""
    return model.predict(_as_2d(X))


def anomaly_suspicion_score(model: IsolationForest, X) -> np.ndarray:
    """Converte o score interno do modelo em um score de suspeicao entre 0 e 1,
    para fins de APRESENTACAO/leitura humana (ex.: mostrar "72% suspeito").

    ATENCAO - NAO USE PARA THRESHOLD+AVALIACAO EM CONJUNTOS DIFERENTES:
    a normalizacao min-max e feita sobre o proprio X passado em CADA
    chamada. Se voce calcular um threshold em cima do score normalizado
    de X_val e aplicar esse threshold ao score normalizado de X_test,
    as duas escalas NAO SAO COMPARAVEIS (cada uma foi normalizada com seu
    proprio min/max), isso e um bug real que ja pegamos neste projeto
    (ver ModuleAutoencoder.py, achado documentado). Para escolher
    threshold na validacao e aplicar no teste, use SEMPRE o score BRUTO
    (`raw_suspicion_score`), nunca este aqui.
    """
    raw_scores = model.decision_function(_as_2d(X))
    inverted = -raw_scores
    min_v, max_v = inverted.min(), inverted.max()
    if max_v - min_v == 0:
        return np.zeros_like(inverted)
    return (inverted - min_v) / (max_v - min_v)


def raw_suspicion_score(model: IsolationForest, X) -> np.ndarray:
    """Score de suspeicao BRUTO (nao normalizado), quanto maior mais suspeito.

    Use esta funcao (nao `anomaly_suspicion_score`) sempre que for
    escolher um threshold num conjunto (ex.: validacao) e aplica-lo em
    outro (ex.: teste), e a mesma escala em qualquer X, diferente da
    versao normalizada, que reescala por chamada e por isso quebra essa
    comparacao entre conjuntos diferentes.
    """
    return -model.decision_function(_as_2d(X))


def calibrate_isolation_forest(X_train, X_val, param_grid: dict = None,
                                random_state: int = 42) -> dict:
    """Grid search NAO-SUPERVISIONADO de hiperparametros do Isolation Forest.

    Aceita QUALQUER combinacao de hiperparametros do scikit-learn (ex.:
    n_estimators, contamination, max_samples, max_features) via
    param_grid, nao esta mais restrito a apenas duas chaves fixas.

    Como o split do projeto garante que treino E validacao so tem inliers
    (nunca vemos anomalia antes do teste), nao ha como otimizar F1/PR-AUC
    na validacao. O criterio usado aqui e o `decision_function` BRUTO do
    scikit-learn (nao a versao normalizada de `anomaly_suspicion_score`):
    escolhe-se a configuracao que maximiza a media do decision_function na
    validacao, ou seja, a que classifica o dado conhecidamente normal
    (validacao) como mais "normal" possivel, sem usar nenhuma label de
    anomalia.

    Retorna um dict com: 'model' (o melhor modelo, ja treinado no treino),
    'params' (hiperparametros escolhidos), 'val_score' (media do
    decision_function bruto na validacao, para o modelo escolhido).
    """
    if param_grid is None:
        param_grid = {
            "n_estimators": [50, 100, 200],
            "contamination": [0.01, 0.05, 0.1],
        }

    X_train = _as_2d(X_train)
    X_val = _as_2d(X_val)

    keys = list(param_grid.keys())
    value_lists = [param_grid[k] for k in keys]

    best_val_score = -np.inf
    best_params = None
    best_model = None

    for combo in itertools.product(*value_lists):
        params = dict(zip(keys, combo))
        model = build_isolation_forest(random_state=random_state, **params)
        fit_isolation_forest(model, X_train)
        val_score = float(np.mean(model.decision_function(X_val)))

        if val_score > best_val_score:
            best_val_score = val_score
            best_params = params
            best_model = model

    return {
        "model": best_model,
        "params": best_params,
        "val_score": best_val_score,
    }