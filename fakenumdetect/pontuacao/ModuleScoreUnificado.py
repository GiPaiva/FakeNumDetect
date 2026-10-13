"""
ModuleScoreUnificado.py

Score de suspeicao unificado: combina as evidencias de multiplos
detectores (estatisticos e de ML) num unico score 0-100 por registro.

HISTORICO DA DECISAO DE DESIGN (revisado nesta versao):
A versao anterior deste modulo usava normalizacao min-max generica e
MEDIA SIMPLES, com a justificativa de que a validacao do projeto, por
desenho, so contem inliers, impossibilitando calibrar pesos por
regressao supervisionada (sem anomalia rotulada, nao ha o que ajustar).

O TCC1 (cap. 2, secao 2.3.2.2) especifica um design mais especifico:
  1. Normalizacao por FORMULA ESPECIFICA por tipo de saida, nao min-max
     generico (ver `normalize_p_value`, `normalize_isolation_forest`,
     `normalize_score_sigmoide`).
  2. Pesos calibrados por REGRESSAO SUPERVISIONADA com regularizacao L2
     (lambda=0.1) sobre dados de validacao rotulados.

O bloqueio de "validacao sem anomalia" foi resolvido em
`ModuleDatasetBundle.generate_kfold_semi_supervised` com o parametro
`incluir_calibracao=True`: cada fold agora tambem produz uma fatia
ROTULADA de calibracao (inliers + anomalias reais do "resto" do fold,
nunca do teste), reaproveitando anomalias que antes eram simplesmente
descartadas. Essa fatia de calibracao (nunca o teste) e o `y_calibracao`
esperado por `calibrate_weights` abaixo.

DESVIO DECLARADO do TCC1: o TCC1 classifica a saida do Benford (e de
GRIM/SPRITE/Shannon/Terminacao) na categoria "p-valor". Mas a adaptacao
por-registro do Benford usada neste projeto (`benford_record_suspicion_
score`, ver ModuleBenford.py) e um escore de SURPRESA (-log2 da
probabilidade esperada do digito observado), NAO um p-valor em [0,1],
e um valor positivo sem limite superior, com a mesma forma matematica do
erro de reconstrucao do Autoencoder. Por isso, aqui o Benford e
normalizado com `normalize_score_sigmoide` (a mesma formula do
Autoencoder), NAO com `normalize_p_value`. Isso e coerente com a decisao
ja documentada em ModuleBenford.py de usar a adaptacao por-registro (nao
o p-valor agregado do teste qui-quadrado classico) para viabilizar a
combinacao por-registro com IF/AE.

GRIM/SPRITE continuam de fora do score unificado (granularidade
incompativel, avaliam tabelas/medias agregadas, nao registros
individuais), como ja documentado nas limitacoes do projeto.
"""

from typing import Dict, List, Optional

import numpy as np

from fakenumdetect.estatisticas.ModuleAnaliseColunas import benford_aplicavel
from fakenumdetect.ModuleExcecoes import InsufficientDataError, InvalidDataTypeError, NoApplicableTechniqueError

METODOS_REGISTRO = ("isolation_forest", "autoencoder", "benford")


# ---------------------------------------------------------------------------
# Quais tecnicas entram no score por registro (TCC1: "fail-fast with
# graceful degradation", tecnica nao aplicavel ao dado sai do score)
# ---------------------------------------------------------------------------

def aplicabilidade_por_registro(X_referencia, min_registros: int = 20, min_valores: int = 100,
                                min_ordens: float = 2.0) -> dict:
    """Decide, a partir dos dados de REFERENCIA (sem rotulos), quais
    tecnicas entram no score por registro, como previsto no TCC1: uma
    tecnica que nao se aplica ao tipo de dado sai do score, com o motivo.

    Regras (nenhuma nova; as mesmas ja usadas na biblioteca):
      - Isolation Forest: aplicavel com pelo menos `min_registros` linhas;
      - Autoencoder: idem e pelo menos 2 colunas (ele aprende comprimindo
        as colunas umas nas outras; com uma coluna nao ha o que comprimir);
      - Benford: so nas colunas em que o teste de Benford se aplica
        (`benford_aplicavel`: pelo menos `min_valores` valores nao nulos
        cobrindo pelo menos `min_ordens` ordens de grandeza entre P1 e
        P99, a regra da analise por coluna e do TCC1). O score por
        registro passa a usar so essas colunas; sem nenhuma, o Benford sai.

    Retorna {metodo: {'aplicavel', 'motivo'}}; o Benford tem tambem
    'colunas' (indices das colunas usadas).
    """
    X = np.asarray(X_referencia, dtype=float)
    if X.ndim != 2:
        raise InvalidDataTypeError("X_referencia deve ser uma matriz (registros x colunas).")
    n, d = X.shape
    poucos = n < min_registros
    motivo_poucos = f"menos de {min_registros} registros na referência ({n})" if poucos else ""
    colunas_b = [j for j in range(d) if benford_aplicavel(X[:, j], min_valores=min_valores,
                                                          min_ordens=min_ordens)["aplicavel"]]
    return {
        "isolation_forest": {"aplicavel": not poucos, "motivo": motivo_poucos},
        "autoencoder": {"aplicavel": not poucos and d >= 2,
                        "motivo": motivo_poucos or ("precisa de pelo menos 2 colunas" if d < 2 else "")},
        "benford": {"aplicavel": bool(colunas_b), "colunas": colunas_b,
                    "motivo": "" if colunas_b else
                    f"nenhuma coluna tem {min_valores} valores cobrindo {min_ordens:g} ordens de grandeza"},
    }


# ---------------------------------------------------------------------------
# Normalizacao por tipo de saida (TCC1, cap. 2, secao 2.3.2.2)
# ---------------------------------------------------------------------------

def normalize_p_value(p: np.ndarray) -> np.ndarray:
    """Normaliza um p-valor (teste estatistico classico, ex.: qui-quadrado
    agregado) para 0-100: snorm = 100 x (1 - p). p-valor baixo (achado
    estatisticamente significativo) vira score ALTO (suspeito)."""
    p = np.asarray(p, dtype=float)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-valor deve estar em [0, 1].")
    return 100.0 * (1.0 - p)


def normalize_isolation_forest(score: np.ndarray) -> np.ndarray:
    """Normaliza o score bruto do Isolation Forest (teoricamente em
    [-1, 1], quanto maior mais suspeito) para 0-100: snorm = 50 x (s+1).

    NOTA HONESTA (validado com dado real, breastw): o `raw_suspicion_
    score` do sklearn na pratica ocupa uma faixa bem mais estreita que
    [-1,1] (observado: aprox. [-0.4, 0.15]), a formula ainda funciona
    (e monotona, produz valores dentro de faixa razoavel), mas o score
    unificado resultante fica com IF ocupando uma faixa mais comprimida
    (aprox. 30-58) do que o teorico 0-100 sugere. Isso deve ser
    reportado no TCC2, nao escondido. Aplica-se `np.clip` por seguranca
    caso o score real extrapole [-1, 1].
    """
    score = np.asarray(score, dtype=float)
    return np.clip(50.0 * (score + 1.0), 0.0, 100.0)


def calibrar_k_sigmoide(score_val: np.ndarray, score_ref: float,
                         percentil_referencia: float = 95,
                         valor_alvo_no_percentil: float = 90.0) -> float:
    """Calibra o parametro `k` da sigmoide (`normalize_score_sigmoide`)
    empiricamente a partir da VALIDACAO (nunca do teste): escolhe k tal
    que o percentil `percentil_referencia` do score de validacao mapeie
    para `valor_alvo_no_percentil` na escala 0-100.

    Resolve k a partir de: valor_alvo/100 = 1 / (1 + exp(-k*(d))), onde
    d = percentil(score_val, percentil_referencia) - score_ref.

    FALLBACK (achado real, validado no FakeData): com folds pequenos
    (poucos registros na validacao), o percentil da validacao pode cair
    ABAIXO de score_ref por puro acaso amostral, nesse caso d <= 0 e a
    formula fechada nao tem solucao valida (k teria que ser negativo,
    invertendo a direcao da sigmoide). Em vez de travar, usa-se um k de
    escala generica: k = 1 / desvio_padrao(score_val), mantem a
    sigmoide bem-comportada (score_ref sempre mapeia para exatamente 50,
    por construcao da formula), so com uma inclinacao menos calibrada.
    Isso e reportado (nao escondido) como limitacao de amostra pequena.
    """
    score_val = np.asarray(score_val, dtype=float)
    d = float(np.percentile(score_val, percentil_referencia)) - score_ref
    if d <= 0:
        desvio = float(np.std(score_val))
        if desvio == 0:
            return 1.0  # score_val constante, qualquer k>0 serve, sigmoide nao varia mesmo
        return 1.0 / desvio

    alvo = valor_alvo_no_percentil / 100.0
    if not (0 < alvo < 1):
        raise ValueError("valor_alvo_no_percentil deve estar em (0, 100).")
    k = float(np.log(alvo / (1 - alvo)) / d)
    return k


def normalize_score_sigmoide(score: np.ndarray, score_ref: float, k: float) -> np.ndarray:
    """Normaliza um score positivo SEM LIMITE SUPERIOR (erro de
    reconstrucao do Autoencoder, ou a adaptacao por-registro do Benford
    usada neste projeto) para 0-100 via sigmoide calibrada:

        snorm = 100 / (1 + exp(-k * (score - score_ref)))

    `score_ref`: valor de referencia onde o score fica em 50 (ex.: media
    do erro/surpresa em dados de TREINO, i.e. dados genuinos).
    `k`: inclinacao da sigmoide, calibrada via `calibrar_k_sigmoide` a
    partir da VALIDACAO (nunca do teste).
    """
    score = np.asarray(score, dtype=float)
    return 100.0 / (1.0 + np.exp(-k * (score - score_ref)))


#,-------------------------------------------------------------------------
# Combinacao: media simples (fallback sem leakage) e media ponderada
# ---------------------------------------------------------------------------

def normalize_score(score: np.ndarray) -> np.ndarray:
    """Normalizacao GENERICA min-max para [0, 1], usada apenas como
    fallback para tipos de saida NAO cobertos pelas formulas especificas
    acima (ex.: prototipagem rapida). Preferir sempre as funcoes
    especificas (`normalize_p_value`, `normalize_isolation_forest`,
    `normalize_score_sigmoide`) quando o tipo de saida for conhecido.

    ATENCAO: normalizacao e feita sobre o proprio array passado, nao
    usar para calibrar threshold em cima de um conjunto e aplicar em
    outro (mesma ressalva de ModuleIsolationForest/ModuleAutoencoder).
    """
    score = np.asarray(score, dtype=float)
    min_v, max_v = score.min(), score.max()
    if max_v - min_v == 0:
        return np.zeros_like(score)
    return (score - min_v) / (max_v - min_v)


def unified_score_average(scores_normalizados: List[np.ndarray]) -> np.ndarray:
    """Score de suspeicao unificado por MEDIA SIMPLES de scores JA
    normalizados (espera-se escala 0-100, ou 0-1, so precisa ser
    consistente entre todos os arrays passados).

    `scores_normalizados`: lista de arrays, um por metodo, todos do
    mesmo tamanho (um valor por registro). Metodos nao aplicaveis ao
    dataset NAO devem entrar nesta lista (nao passar como zero).
    """
    if not scores_normalizados:
        raise NoApplicableTechniqueError("Nenhum score fornecido para combinar.")
    stacked = np.stack(scores_normalizados, axis=0)
    return stacked.mean(axis=0)


def calibrate_weights(scores_normalizados_calibracao: Dict[str, np.ndarray],
                       y_calibracao: np.ndarray,
                       l2_lambda: float = 0.1) -> dict:
    """Calibra os pesos do score unificado por regressao logistica com
    regularizacao L2 (TCC1, cap. 2, secao 2.3.2.2), usando a fatia de
    CALIBRACAO (rotulada, nunca o teste, ver
    `ModuleDatasetBundle.generate_kfold_semi_supervised(...,
    incluir_calibracao=True)`).

    `scores_normalizados_calibracao`: dict {nome_metodo: array de scores
    JA normalizados (0-100) na fatia de calibracao}.
    `y_calibracao`: rotulos (0/1) da fatia de calibracao, PRECISA ter
    as duas classes, senao a regressao logistica nao converge para nada
    informativo.
    `l2_lambda`: forca da regularizacao L2 (TCC1 especifica 0.1). Em
    sklearn, C = 1/lambda.

    Retorna dict com:
      - 'pesos': {nome_metodo: peso}, SEMPRE nao-negativos e somando 1
        (coeficientes negativos da regressao sao truncados em 0, um
        metodo que anti-correlaciona com a classe positiva nao deveria
        SUBTRAIR suspeita dos outros; isso e reportado explicitamente
        em 'coeficientes_brutos' para nao esconder o achado).
      - 'coeficientes_brutos': coeficientes originais da regressao
        (podem ser negativos, sinal de que aquele metodo, sozinho, nao
        e informativo ou e ate contra-indicativo nessa fatia).
      - 'intercepto': intercepto da regressao logistica.
      - 'n_calibracao', 'n_anomalias_calibracao': tamanho da fatia usada.
    """
    from sklearn.linear_model import LogisticRegression

    if not scores_normalizados_calibracao:
        raise NoApplicableTechniqueError("Nenhum score fornecido para calibrar pesos.")

    y_calibracao = np.asarray(y_calibracao)
    if len(np.unique(y_calibracao)) < 2:
        raise InsufficientDataError(
            "A fatia de calibracao precisa ter as DUAS classes (normal e "
            "anomalia) para a regressao logistica calibrar pesos, "
            "verifique se `incluir_calibracao=True` foi usado ao gerar "
            "os folds e se o dataset tem anomalias suficientes."
        )

    nomes = list(scores_normalizados_calibracao.keys())
    X = np.stack([np.asarray(scores_normalizados_calibracao[n], dtype=float) / 100.0
                  for n in nomes], axis=1)  # escala 0-1 para a regressao

    if l2_lambda <= 0:
        raise ValueError("l2_lambda deve ser > 0.")
    modelo = LogisticRegression(C=1.0 / l2_lambda, max_iter=1000)  # L2 e o default do sklearn
    modelo.fit(X, y_calibracao)

    coef_brutos = {n: float(c) for n, c in zip(nomes, modelo.coef_[0])}
    coef_truncados = np.clip(modelo.coef_[0], a_min=0.0, a_max=None)
    soma = coef_truncados.sum()
    if soma == 0:
        # nenhum metodo teve coeficiente positivo, fallback p/ pesos iguais
        pesos_arr = np.ones(len(nomes)) / len(nomes)
    else:
        pesos_arr = coef_truncados / soma

    return {
        "pesos": {n: float(w) for n, w in zip(nomes, pesos_arr)},
        "coeficientes_brutos": coef_brutos,
        "intercepto": float(modelo.intercept_[0]),
        "n_calibracao": len(y_calibracao),
        "n_anomalias_calibracao": int((y_calibracao == 1).sum()),
        "l2_lambda": l2_lambda,
    }


def unified_score_weighted(scores_normalizados: List[np.ndarray], weights: List[float]) -> np.ndarray:
    """Score de suspeicao unificado por MEDIA PONDERADA de scores JA
    normalizados. `weights` normalmente vem de `calibrate_weights`
    (calibrados na fatia de calibracao, nunca no teste sendo avaliado).
    """
    if not scores_normalizados:
        raise NoApplicableTechniqueError("Nenhum score fornecido para combinar.")
    if len(scores_normalizados) != len(weights):
        raise ValueError(
            f"scores e weights devem ter o mesmo tamanho "
            f"({len(scores_normalizados)} vs {len(weights)})."
        )
    if sum(weights) == 0:
        raise ValueError("A soma dos pesos nao pode ser zero.")

    stacked = np.stack(scores_normalizados, axis=0)
    weights_arr = np.asarray(weights, dtype=float).reshape(-1, 1)
    weights_arr = weights_arr / weights_arr.sum()  # normaliza pesos para somar 1
    return (stacked * weights_arr).sum(axis=0)


# ---------------------------------------------------------------------------
# Ensemble supervisionado (TCC1, cap. 2, secao 2.3.2.2.4): alternativa a
# media ponderada, comparada formalmente no TCC2.
# ---------------------------------------------------------------------------

def treinar_ensemble_logistico(scores_normalizados_calibracao: Dict[str, np.ndarray],
                                y_calibracao: np.ndarray,
                                l2_lambda: float = 0.1):
    """Treina um ensemble supervisionado por regressao logistica sobre os
    scores normalizados (0-100) da fatia de CALIBRACAO, alternativa a
    `calibrate_weights` (que extrai pesos lineares dos coeficientes).
    Aqui o modelo inteiro e retornado; a combinacao final usa
    `modelo.predict_proba` diretamente (nao uma media ponderada linear
    simples), o que permite a regressao capturar interacoes implicitas
    entre as features atraves do proprio ajuste, embora a fronteira de
    decisao em si ainda seja linear nas features normalizadas.

    Retorna o modelo sklearn ja ajustado (`fit`). Use `aplicar_ensemble`
    para gerar o score 0-100 em qualquer outro conjunto (val ou teste).
    """
    from sklearn.linear_model import LogisticRegression

    if not scores_normalizados_calibracao:
        raise NoApplicableTechniqueError("Nenhum score fornecido para treinar o ensemble.")
    y_calibracao = np.asarray(y_calibracao)
    if len(np.unique(y_calibracao)) < 2:
        raise InsufficientDataError(
            "A fatia de calibracao precisa ter as DUAS classes para "
            "treinar o ensemble supervisionado."
        )

    nomes = sorted(scores_normalizados_calibracao.keys())
    X = np.stack([np.asarray(scores_normalizados_calibracao[n], dtype=float) / 100.0
                  for n in nomes], axis=1)
    modelo = LogisticRegression(C=1.0 / l2_lambda, max_iter=1000)
    modelo.fit(X, y_calibracao)
    modelo._fnd_ordem_features = nomes  # guarda a ordem das colunas p/ aplicar depois
    return modelo


def treinar_ensemble_mlp(scores_normalizados_calibracao: Dict[str, np.ndarray],
                          y_calibracao: np.ndarray,
                          hidden_layer_sizes=(4,),
                          alpha: float = 0.1,
                          random_state: int = 42):
    """Treina um ensemble supervisionado por rede neural pequena (MLP),
    a outra alternativa citada no TCC1 (2.3.2.2.4). Rede pequena de
    proposito (uma camada oculta de poucos neuronios, `alpha` alto de
    regularizacao L2) porque a fatia de calibracao costuma ser pequena
    (ex.: FakeData), uma rede grande overfitaria com facilidade.

    Retorna o modelo sklearn ja ajustado. Use `aplicar_ensemble` para
    gerar o score 0-100 em qualquer outro conjunto.
    """
    from sklearn.neural_network import MLPClassifier

    if not scores_normalizados_calibracao:
        raise NoApplicableTechniqueError("Nenhum score fornecido para treinar o ensemble.")
    y_calibracao = np.asarray(y_calibracao)
    if len(np.unique(y_calibracao)) < 2:
        raise InsufficientDataError(
            "A fatia de calibracao precisa ter as DUAS classes para "
            "treinar o ensemble supervisionado."
        )

    nomes = sorted(scores_normalizados_calibracao.keys())
    X = np.stack([np.asarray(scores_normalizados_calibracao[n], dtype=float) / 100.0
                  for n in nomes], axis=1)
    modelo = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes, alpha=alpha,
        max_iter=2000, random_state=random_state,
    )
    modelo.fit(X, y_calibracao)
    modelo._fnd_ordem_features = nomes
    return modelo


def aplicar_ensemble(modelo, scores_normalizados: Dict[str, np.ndarray]) -> np.ndarray:
    """Aplica um modelo treinado por `treinar_ensemble_logistico` ou
    `treinar_ensemble_mlp` a um novo conjunto (val ou teste), retornando
    o score de suspeicao 0-100 (probabilidade da classe positiva x 100).

    Usa `modelo._fnd_ordem_features` (guardada no treino) para garantir
    que as colunas entrem na MESMA ordem usada no fit, essencial,
    sklearn nao valida isso sozinho.
    """
    nomes = modelo._fnd_ordem_features
    faltando = [n for n in nomes if n not in scores_normalizados]
    if faltando:
        raise ValueError(f"Faltam scores para: {faltando} (esperados: {nomes}).")
    X = np.stack([np.asarray(scores_normalizados[n], dtype=float) / 100.0 for n in nomes], axis=1)
    proba = modelo.predict_proba(X)[:, 1]
    return proba * 100.0
