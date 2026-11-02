"""
ModuleFakeNumDetect.py

Interface unica da biblioteca, no padrao fit/detect/report proposto no
TCC1. Orquestra os modulos existentes, sem metodo novo: reproduz o
mesmo pipeline da validacao cruzada (experiments/run_kfold_comparacao.py).

    det = FakeNumDetect()
    det.fit(dados_de_referencia)       # dados que se acredita genuinos
    res = det.detect(dados_novos)      # score 0-100 por registro + analise por coluna
    det.report(res, "relatorio.html")

fit(X):
  - com regras_aplicabilidade=True (opcional), decide quais tecnicas
    entram no score por registro (aplicabilidade_por_registro, regra
    prevista no TCC1): uma tecnica que nao se aplica ao tipo de dado sai do
    score, com aviso e motivo; o Benford usa so as colunas aplicaveis;
  - separa 80/20 os dados de referencia em treino e validacao
    (split_train_for_pseudo_validation);
  - Isolation Forest: calibrate_isolation_forest nos dados originais,
    com os valores do artigo original (DEFAULT_IF_PARAMS);
  - Sparse Autoencoder: padronizacao ajustada no treino; arquitetura
    escolhida pela menor perda de validacao sem esparsidade, lambda pela
    regra de choose_sparsity_lambda e modelo final treinado com esse lambda;
  - Benford por registro: benford_record_suspicion_score;
  - normalizacao 0-100 de cada tecnica (IF: 50 x (s + 1); AE e Benford:
    sigmoide com referencia na media do treino e inclinacao calibrada na
    validacao);
  - combinacao por MEDIA SIMPLES. Os pesos calibrados por regressao
    logistica so sao usados se forem informados dados ROTULADOS
    (X_cal, y_cal, com as duas classes): sem rotulos nao ha como
    calibra-los;
  - limiar: percentil 95 do score unificado na validacao.

detect(X): scores por registro, sinalizacao (score >= limiar), analise
por coluna (analisar_colunas), o LAUDO do lote com as sete tecnicas
(ModuleLaudo: cada tecnica diz quanto suspeita do lote inteiro, ou por que
nao se aplica, e todas juntas pela correcao de Simes) e, se
`colunas_comparaveis` for informado, a consistencia do arredondamento
entre essas colunas. GRIM e SPRITE entram no laudo quando
`estatisticas_publicadas` e informado.

report(resultado, caminho): relatorio HTML (gerar_relatorio_html).

AVISOS (resultados do TCC2, ver README):
  - os dados de referencia precisam ser genuinos: 5% de registros
    fabricados no treino derrubaram o F1 do autoencoder em 36,5% no
    AcademicAnomaly, e nenhuma das quatro mitigacoes testadas resolveu;
  - Benford e terminacao acusam desvio de uma distribuicao de
    referencia, e nao fabricacao: dados genuinos que nao seguem a
    referencia sao sinalizados (caso do seguro);
  - o limiar do percentil 95 sinaliza, por construcao, cerca de 5% dos
    registros genuinos.
"""

import warnings
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from fakenumdetect.estatisticas.ModuleAnaliseColunas import analisar_colunas
from fakenumdetect.estatisticas.ModuleBenford import benford_record_suspicion_score
from fakenumdetect.estatisticas.ModuleConsistenciaArredondamento import comparar_arredondamento
from fakenumdetect.ml.ModuleAutoencoder import calibrate_autoencoder, choose_sparsity_lambda, reconstruction_error
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score
from fakenumdetect.pontuacao.ModuleLaudo import _validar_nivel, gerar_laudo, preparar_referencia
from fakenumdetect.pontuacao.ModuleScoreUnificado import (
    METODOS_REGISTRO,
    aplicabilidade_por_registro,
    calibrar_k_sigmoide,
    calibrate_weights,
    normalize_isolation_forest,
    normalize_score_sigmoide,
    unified_score_average,
    unified_score_weighted,
)
from fakenumdetect.preprocessamento.ModuleDatasetBundle import split_train_for_pseudo_validation
from fakenumdetect.relatorio.ModuleRelatorio import gerar_relatorio_html
from fakenumdetect.ModuleExcecoes import EmptyDataError, InsufficientDataError, InvalidDataTypeError

METODOS = METODOS_REGISTRO
NOMES_TECNICAS = {"isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder", "benford": "Benford"}
MIN_REGISTROS_REFERENCIA = 20


@dataclass
class ResultadoDeteccao:
    """Saida de FakeNumDetect.detect.

    `registros`: DataFrame com uma linha por registro (mesmo indice da
    entrada), uma coluna score_<tecnica> por tecnica usada, score_unificado
    (todas 0-100) e sinalizado.
    `limiar`: limiar do score unificado. `colunas`: saida de
    analisar_colunas. `arredondamento`: uma saida de
    comparar_arredondamento por grupo de colunas comparaveis (ou None).
    `tecnicas`: 'usadas' (lista), 'excluidas' ({tecnica: motivo}) e
    'colunas_benford' (colunas usadas pelo Benford por registro) e
    'regras_aplicabilidade' (se a regra de aplicabilidade estava ligada).
    `laudo`: saida de gerar_laudo; `laudo["tabela"]` tem uma linha por
    tecnica (suspeicao 0-100 do lote, se acusa e o que encontrou, ou o
    motivo de nao se aplicar) e a linha 'Juntas'.
    """
    registros: pd.DataFrame
    limiar: float
    colunas: dict
    arredondamento: Optional[list] = None
    pesos: dict = field(default_factory=dict)
    tecnicas: dict = field(default_factory=dict)
    laudo: Optional[dict] = None


class FakeNumDetect:
    """Detector de dados numericos possivelmente fabricados.

    Parametros:
      - `alpha`, `correcao`: nivel e correcao (bh, bonferroni ou nenhuma)
        da analise por coluna e da consistencia do arredondamento;
      - `parametros_if`: hiperparametros do Isolation Forest (padrao:
        DEFAULT_IF_PARAMS, valores do artigo original; contamination nao
        e aceita, ver calibrate_isolation_forest);
      - `grade_ae`: grade de arquitetura do autoencoder (padrao: a de
        calibrate_autoencoder);
      - `sparsity_lambda`: None escolhe pela regra de
        choose_sparsity_lambda; um numero fixa o valor;
      - `epocas`, `paciencia`: treino do autoencoder;
      - `fracao_validacao`: parte da referencia usada como validacao;
      - `percentil_limiar`: percentil do score unificado na validacao
        usado como limiar;
      - `regras_aplicabilidade`: False (padrao) usa sempre as tres
        tecnicas, com o Benford em todas as colunas (versao do estudo
        principal); True tira do score por registro as tecnicas que nao se
        aplicam ao dado (regra do TCC1). Na validacao cruzada, a regra nao
        melhorou o score em nenhum dos 4 datasets e piorou a media ponderada
        no AcademicAnomaly (results_aplicabilidade_registro.jsonl), por isso
        e opcao, e nao padrao; sem rotulos, ela evita que uma tecnica que nao
        se aplica dilua as outras na media simples;
      - `confianca_referencia` (0 a 5, padrao 5): no laudo, com que regua
        os testes de digitos comparam o lote: 5 = so os dados de referencia
        do fit, 0 = so a regra teorica (Lei de Benford e finais
        uniformes), niveis intermediarios misturam as duas (ModuleLaudo);
      - `rigor` (0 a 5, padrao 5): alarme falso aceito para a coluna
        "acusa" do laudo, de 5% (nivel 5) a 0,1% (nivel 0). Escolha os dois
        niveis ANTES de olhar o resultado; o laudo registra os niveis usados;
      - `n_sorteios`: lotes honestos sorteados por coluna no laudo;
      - `random_state`: semente de todas as etapas.
    """

    def __init__(self, alpha: float = 0.05, correcao: str = "bh", parametros_if: Optional[dict] = None,
                 grade_ae: Optional[dict] = None, sparsity_lambda: Optional[float] = None,
                 epocas: int = 100, paciencia: int = 10, fracao_validacao: float = 0.2,
                 percentil_limiar: float = 95, regras_aplicabilidade: bool = False,
                 confianca_referencia: int = 5, rigor: int = 5, n_sorteios: int = 1000, random_state: int = 42):
        self.alpha = alpha
        self.correcao = correcao
        self.parametros_if = parametros_if
        self.grade_ae = grade_ae
        self.sparsity_lambda = sparsity_lambda
        self.epocas = epocas
        self.paciencia = paciencia
        self.fracao_validacao = fracao_validacao
        self.percentil_limiar = percentil_limiar
        self.regras_aplicabilidade = regras_aplicabilidade
        self.confianca_referencia = _validar_nivel("confianca_referencia", confianca_referencia)
        self.rigor = _validar_nivel("rigor", rigor)
        self.n_sorteios = n_sorteios
        self.random_state = random_state
        self.ajustado_ = False

    # ------------------------------------------------------------------
    # entrada
    # ------------------------------------------------------------------
    def _matriz(self, X, ajustando: bool):
        """Converte X (DataFrame ou matriz) em float, conferindo colunas."""
        if isinstance(X, pd.DataFrame):
            nomes = [str(c) for c in X.columns]
            if not ajustando and nomes != self.colunas_:
                raise InvalidDataTypeError(f"As colunas devem ser as mesmas do fit, na mesma ordem: {self.colunas_}.")
            texto = [str(c) for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
            if texto:
                raise InvalidDataTypeError(f"Colunas nao numericas: {texto}. Remova-as ou converta-as em numeros; "
                                           "um identificador pode virar o indice do DataFrame (ex.: set_index).")
            indice = X.index
            M = X.to_numpy(dtype=float)
        else:
            try:
                M = np.asarray(X, dtype=float)
            except (TypeError, ValueError) as erro:
                raise InvalidDataTypeError("X contem valores nao numericos; use so colunas numericas "
                                           f"(detalhe: {erro}).") from None
            if M.ndim != 2:
                raise InvalidDataTypeError("X deve ser uma matriz (registros x colunas).")
            nomes = [f"col{j}" for j in range(M.shape[1])]
            if not ajustando and M.shape[1] != len(self.colunas_):
                raise InvalidDataTypeError(f"X deve ter {len(self.colunas_)} colunas, como no fit.")
            indice = pd.RangeIndex(len(M))
        if M.size == 0:
            raise EmptyDataError("X esta vazio: informe pelo menos um registro e uma coluna.")
        if not np.all(np.isfinite(M)):
            raise InvalidDataTypeError("X contem valores ausentes ou infinitos; trate-os antes (os modelos nao os aceitam).")
        return M, nomes, indice

    def _scores_brutos(self, M):
        calculo = {"isolation_forest": lambda: raw_suspicion_score(self.modelo_if_, M),
                   "autoencoder": lambda: reconstruction_error(self.modelo_ae_, self.scaler_.transform(M)),
                   "benford": lambda: benford_record_suspicion_score(M[:, self.colunas_benford_])}
        return {m: calculo[m]() for m in self.metodos_}

    def _normalizar(self, brutos):
        return {m: normalize_isolation_forest(brutos[m]) if m == "isolation_forest"
                else normalize_score_sigmoide(brutos[m], *self.sigmoide_[m]) for m in brutos}

    def _unificar(self, norm):
        if self.pesos_:
            return unified_score_weighted([norm[m] for m in self.metodos_],
                                          weights=[self.pesos_[m] for m in self.metodos_])
        return unified_score_average([norm[m] for m in self.metodos_])

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------
    def fit(self, X, X_cal=None, y_cal=None) -> "FakeNumDetect":
        """Ajusta os modelos em dados de referencia (que se acredita
        genuinos). `X_cal`/`y_cal` (opcionais, juntos): dados ROTULADOS
        (1 = fabricado) para calibrar os pesos do score unificado."""
        if (X_cal is None) != (y_cal is None):
            raise ValueError("Informe X_cal e y_cal juntos, ou nenhum dos dois.")
        M, self.colunas_, _ = self._matriz(X, ajustando=True)
        if len(M) < MIN_REGISTROS_REFERENCIA:
            raise InsufficientDataError(f"A referencia precisa de pelo menos {MIN_REGISTROS_REFERENCIA} registros "
                                        f"(recebidos: {len(M)}).")

        if self.regras_aplicabilidade:
            self.aplicabilidade_ = aplicabilidade_por_registro(M, min_registros=MIN_REGISTROS_REFERENCIA)
        else:
            self.aplicabilidade_ = {m: {"aplicavel": True, "motivo": ""} for m in METODOS}
            self.aplicabilidade_["benford"]["colunas"] = list(range(M.shape[1]))
        self.metodos_ = [m for m in METODOS if self.aplicabilidade_[m]["aplicavel"]]
        self.colunas_benford_ = self.aplicabilidade_["benford"]["colunas"]
        for m in METODOS:
            if m not in self.metodos_:
                warnings.warn(f"{NOMES_TECNICAS[m]} fora do score por registro: {self.aplicabilidade_[m]['motivo']}.",
                              stacklevel=2)

        tr, va = split_train_for_pseudo_validation(len(M), val_fraction=self.fracao_validacao,
                                                   random_state=self.random_state)
        X_tr, X_va = M[tr], M[va]

        self.modelo_if_ = calibrate_isolation_forest(X_tr, X_va, param_grid=self.parametros_if,
                                                     random_state=self.random_state)["model"]

        if "autoencoder" in self.metodos_:
            self.scaler_ = StandardScaler().fit(X_tr)
            X_tr_s, X_va_s = self.scaler_.transform(X_tr), self.scaler_.transform(X_va)
            kw = dict(epochs=self.epocas, patience=self.paciencia, random_state=self.random_state)
            if self.sparsity_lambda is None:
                arquitetura = calibrate_autoencoder(X_tr_s, X_va_s, param_grid=self.grade_ae, sparsity_lambda=0.0,
                                                    **kw)["params"]
                arquitetura.pop("sparsity_lambda")
                self.sparsity_lambda_ = choose_sparsity_lambda(X_tr_s, X_va_s, arquitetura, **kw)["sparsity_lambda"]
                grade_final = {k: [v] for k, v in arquitetura.items()}
            else:
                self.sparsity_lambda_ = float(self.sparsity_lambda)
                grade_final = self.grade_ae
            calib = calibrate_autoencoder(X_tr_s, X_va_s, param_grid=grade_final,
                                          sparsity_lambda=self.sparsity_lambda_, **kw)
            self.modelo_ae_, self.parametros_ae_ = calib["model"], calib["params"]

        brutos_tr, brutos_va = self._scores_brutos(X_tr), self._scores_brutos(X_va)
        self.sigmoide_ = {}
        for m in (m for m in ("autoencoder", "benford") if m in self.metodos_):
            ref = float(brutos_tr[m].mean())
            self.sigmoide_[m] = (ref, calibrar_k_sigmoide(brutos_va[m], score_ref=ref))

        self.pesos_ = {}
        if X_cal is not None:
            M_cal, _, _ = self._matriz(X_cal, ajustando=False)
            self.pesos_ = calibrate_weights(self._normalizar(self._scores_brutos(M_cal)),
                                            np.asarray(y_cal), l2_lambda=0.1)["pesos"]

        self.limiar_ = float(np.percentile(self._unificar(self._normalizar(brutos_va)), self.percentil_limiar))
        # laudo: limite de cada tecnica por registro (p95 da validacao) e digitos da referencia
        self.limites_laudo_ = {m: float(np.percentile(brutos_va[m], 95))
                               for m in ("isolation_forest", "autoencoder") if m in self.metodos_}
        self.referencia_digitos_ = preparar_referencia(M)
        self.ajustado_ = True
        return self

    def detect(self, X, colunas_comparaveis: Optional[Sequence[Sequence[str]]] = None,
               estatisticas_publicadas: Optional[pd.DataFrame] = None) -> ResultadoDeteccao:
        """Pontua cada registro de X, analisa suas colunas e monta o laudo
        do lote (X inteiro) com as sete tecnicas.

        `colunas_comparaveis`: grupos de nomes de colunas produzidas pelo
        mesmo processo (ex.: [["leitura_inicial", "leitura_final"]]), para
        o teste de consistencia do arredondamento. O teste nao diz qual
        coluna do par e a fabricada.
        `estatisticas_publicadas`: tabela opcional de estatisticas
        publicadas sobre os mesmos dados (colunas 'media' e 'n' e, para o
        SPRITE, 'dp', 'minimo' e 'maximo'; media e dp como texto), para o
        GRIM e o SPRITE do laudo."""
        if not self.ajustado_:
            raise RuntimeError("Chame fit antes de detect.")
        M, nomes, indice = self._matriz(X, ajustando=False)
        brutos = self._scores_brutos(M)
        norm = self._normalizar(brutos)
        unificado = self._unificar(norm)
        registros = pd.DataFrame({f"score_{m}": norm[m] for m in self.metodos_}, index=indice)
        registros["score_unificado"] = unificado
        registros["sinalizado"] = unificado >= self.limiar_

        arredondamento = None
        if colunas_comparaveis is not None:
            arredondamento = []
            for grupo in colunas_comparaveis:
                faltando = [c for c in grupo if c not in nomes]
                if faltando:
                    raise ValueError(f"Colunas comparaveis inexistentes: {faltando}.")
                arredondamento.append(comparar_arredondamento({c: M[:, nomes.index(c)] for c in grupo},
                                                              alpha=self.alpha, correcao=self.correcao))

        tecnicas = {"usadas": list(self.metodos_),
                    "excluidas": {m: self.aplicabilidade_[m]["motivo"] for m in METODOS if m not in self.metodos_},
                    "colunas_benford": [nomes[j] for j in self.colunas_benford_] if "benford" in self.metodos_ else [],
                    "regras_aplicabilidade": self.regras_aplicabilidade}
        laudo = gerar_laudo(M, nomes, self.referencia_digitos_,
                            {m: (brutos[m], lim) for m, lim in self.limites_laudo_.items()},
                            excluidas=tecnicas["excluidas"], estatisticas_publicadas=estatisticas_publicadas,
                            confianca_referencia=self.confianca_referencia, rigor=self.rigor,
                            n_sorteios=self.n_sorteios, random_state=self.random_state)
        return ResultadoDeteccao(registros=registros, limiar=self.limiar_,
                                 colunas=analisar_colunas(M, nomes, alpha=self.alpha, correcao=self.correcao),
                                 arredondamento=arredondamento, pesos=dict(self.pesos_), tecnicas=tecnicas,
                                 laudo=laudo)

    def report(self, resultado: ResultadoDeteccao, caminho: str, titulo: str = "Relatório FakeNumDetect",
               descricao_dados: Optional[str] = None) -> str:
        """Gera o relatorio HTML do resultado de detect e devolve o caminho.
        A consistencia do arredondamento fica so no objeto de resultado."""
        return gerar_relatorio_html(caminho, titulo=titulo,
                                    scores_registros=resultado.registros["score_unificado"].to_numpy(),
                                    limiar_registros=resultado.limiar,
                                    ids_registros=list(resultado.registros.index),
                                    analise_colunas=resultado.colunas, descricao_dados=descricao_dados,
                                    tecnicas=resultado.tecnicas or None, laudo=resultado.laudo)
