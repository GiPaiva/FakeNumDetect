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

    Parametros default sao os do scikit-learn, que sao os do artigo
    original (LIU; TING; ZHOU, 2008): 100 arvores, subamostra de ate 256
    registros por arvore e contamination="auto" (limiar interno 0,5).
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


# Valores do artigo original (LIU; TING; ZHOU, 2008), que sao tambem os
# padroes do scikit-learn: 100 arvores e subamostra de ate 256 registros
# ("auto" = min(256, n)). contamination fica sempre "auto".
DEFAULT_IF_PARAMS = {"n_estimators": 100, "max_samples": "auto"}


def calibrate_isolation_forest(X_train, X_val, param_grid: dict = None,
                                random_state: int = 42) -> dict:
    """Treina o Isolation Forest com os valores do artigo original.

    Sem `param_grid`, usa DEFAULT_IF_PARAMS, sem busca: o treino e a
    validacao do projeto so tem registros normais, e nenhum criterio sem
    rotulos mede a deteccao. O criterio antigo (maior media do
    decision_function na validacao) nao servia: decision_function =
    score_samples - offset_, e offset_ e o percentil `contamination` dos
    scores de treino; a media era maior sempre na menor contamination da
    grade, e com o limiar no percentil 95 da validacao a contamination nao
    muda nenhum registro de lado (F1 e PR-AUC identicos).

    `contamination` NAO pode entrar em `param_grid` (ValueError): ela so
    desloca todos os scores pela mesma constante. Com "auto", o offset e
    fixo em -0,5, a constante do artigo original, e a normalizacao 0-100
    do score unificado (50 x (s + 1)) deixa de depender da grade.

    Com uma grade de varias combinacoes (uso exploratorio), o criterio
    continua o da maior media do decision_function na validacao, que
    agora so compara score_samples (offset fixo), mas nao tem relacao
    demonstrada com a deteccao.

    Retorna um dict com: 'model' (ja treinado no treino), 'params'
    (hiperparametros usados) e 'val_score' (media do decision_function
    bruto na validacao).
    """
    if param_grid is None:
        param_grid = {k: [v] for k, v in DEFAULT_IF_PARAMS.items()}
    if "contamination" in param_grid:
        raise ValueError(
            "contamination nao pode entrar no param_grid: ela so desloca todos os "
            "scores (offset_) e nao muda a ordem dos registros; o modelo usa "
            "contamination='auto' (offset fixo do artigo original)."
        )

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
