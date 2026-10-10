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
  - separa 80/20 os dados de referencia em treino e validacao
    (split_train_for_pseudo_validation);
  - Isolation Forest: calibrate_isolation_forest nos dados originais;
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
por coluna (analisar_colunas) e, se `colunas_comparaveis` for informado,
a consistencia do arredondamento entre essas colunas.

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
from fakenumdetect.pontuacao.ModuleScoreUnificado import (
    calibrar_k_sigmoide,
    calibrate_weights,
    normalize_isolation_forest,
    normalize_score_sigmoide,
    unified_score_average,
    unified_score_weighted,
)
from fakenumdetect.preprocessamento.ModuleDatasetBundle import split_train_for_pseudo_validation
from fakenumdetect.relatorio.ModuleRelatorio import gerar_relatorio_html

METODOS = ("isolation_forest", "autoencoder", "benford")
MIN_REGISTROS_REFERENCIA = 20


@dataclass
class ResultadoDeteccao:
    """Saida de FakeNumDetect.detect.

    `registros`: DataFrame com uma linha por registro (mesmo indice da
    entrada) e as colunas score_isolation_forest, score_autoencoder,
    score_benford, score_unificado (todas 0-100) e sinalizado.
    `limiar`: limiar do score unificado. `colunas`: saida de
    analisar_colunas. `arredondamento`: uma saida de
    comparar_arredondamento por grupo de colunas comparaveis (ou None).
    """
    registros: pd.DataFrame
    limiar: float
    colunas: dict
    arredondamento: Optional[list] = None
    pesos: dict = field(default_factory=dict)


class FakeNumDetect:
    """Detector de dados numericos possivelmente fabricados.

    Parametros:
      - `alpha`, `correcao`: nivel e correcao (bh, bonferroni ou nenhuma)
        da analise por coluna e da consistencia do arredondamento;
      - `parametros_if`: grade do Isolation Forest (padrao: a de
        calibrate_isolation_forest);
      - `grade_ae`: grade de arquitetura do autoencoder (padrao: a de
        calibrate_autoencoder);
      - `sparsity_lambda`: None escolhe pela regra de
        choose_sparsity_lambda; um numero fixa o valor;
      - `epocas`, `paciencia`: treino do autoencoder;
      - `fracao_validacao`: parte da referencia usada como validacao;
      - `percentil_limiar`: percentil do score unificado na validacao
        usado como limiar;
      - `random_state`: semente de todas as etapas.
    """

    def __init__(self, alpha: float = 0.05, correcao: str = "bh", parametros_if: Optional[dict] = None,
                 grade_ae: Optional[dict] = None, sparsity_lambda: Optional[float] = None,
                 epocas: int = 100, paciencia: int = 10, fracao_validacao: float = 0.2,
                 percentil_limiar: float = 95, random_state: int = 42):
        self.alpha = alpha
        self.correcao = correcao
        self.parametros_if = parametros_if
        self.grade_ae = grade_ae
        self.sparsity_lambda = sparsity_lambda
        self.epocas = epocas
        self.paciencia = paciencia
        self.fracao_validacao = fracao_validacao
        self.percentil_limiar = percentil_limiar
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
                raise ValueError(f"As colunas devem ser as mesmas do fit, na mesma ordem: {self.colunas_}.")
            texto = [str(c) for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
            if texto:
                raise ValueError(f"Colunas nao numericas: {texto}. Remova-as ou converta-as em numeros; "
                                 "um identificador pode virar o indice do DataFrame (ex.: set_index).")
            indice = X.index
            M = X.to_numpy(dtype=float)
        else:
            try:
                M = np.asarray(X, dtype=float)
            except (TypeError, ValueError) as erro:
                raise ValueError("X contem valores nao numericos; use so colunas numericas "
                                 f"(detalhe: {erro}).") from None
            if M.ndim != 2:
                raise ValueError("X deve ser uma matriz (registros x colunas).")
            nomes = [f"col{j}" for j in range(M.shape[1])]
            if not ajustando and M.shape[1] != len(self.colunas_):
                raise ValueError(f"X deve ter {len(self.colunas_)} colunas, como no fit.")
            indice = pd.RangeIndex(len(M))
        if not np.all(np.isfinite(M)):
            raise ValueError("X contem valores ausentes ou infinitos; trate-os antes (os modelos nao os aceitam).")
        return M, nomes, indice

    def _scores_brutos(self, M):
        return {"isolation_forest": raw_suspicion_score(self.modelo_if_, M),
                "autoencoder": reconstruction_error(self.modelo_ae_, self.scaler_.transform(M)),
                "benford": benford_record_suspicion_score(M)}

    def _normalizar(self, brutos):
        return {"isolation_forest": normalize_isolation_forest(brutos["isolation_forest"]),
                "autoencoder": normalize_score_sigmoide(brutos["autoencoder"], *self.sigmoide_["autoencoder"]),
                "benford": normalize_score_sigmoide(brutos["benford"], *self.sigmoide_["benford"])}

    def _unificar(self, norm):
        if self.pesos_:
            return unified_score_weighted([norm[m] for m in METODOS], weights=[self.pesos_[m] for m in METODOS])
        return unified_score_average([norm[m] for m in METODOS])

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
            raise ValueError(f"A referencia precisa de pelo menos {MIN_REGISTROS_REFERENCIA} registros.")

        tr, va = split_train_for_pseudo_validation(len(M), val_fraction=self.fracao_validacao,
                                                   random_state=self.random_state)
        X_tr, X_va = M[tr], M[va]

        self.modelo_if_ = calibrate_isolation_forest(X_tr, X_va, param_grid=self.parametros_if,
                                                     random_state=self.random_state)["model"]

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
        for m in ("autoencoder", "benford"):
            ref = float(brutos_tr[m].mean())
            self.sigmoide_[m] = (ref, calibrar_k_sigmoide(brutos_va[m], score_ref=ref))

        self.pesos_ = {}
        if X_cal is not None:
            M_cal, _, _ = self._matriz(X_cal, ajustando=False)
            self.pesos_ = calibrate_weights(self._normalizar(self._scores_brutos(M_cal)),
                                            np.asarray(y_cal), l2_lambda=0.1)["pesos"]

        self.limiar_ = float(np.percentile(self._unificar(self._normalizar(brutos_va)), self.percentil_limiar))
        self.ajustado_ = True
        return self

    def detect(self, X, colunas_comparaveis: Optional[Sequence[Sequence[str]]] = None) -> ResultadoDeteccao:
        """Pontua cada registro de X e analisa suas colunas.

        `colunas_comparaveis`: grupos de nomes de colunas produzidas pelo
        mesmo processo (ex.: [["leitura_inicial", "leitura_final"]]), para
        o teste de consistencia do arredondamento. O teste nao diz qual
        coluna do par e a fabricada."""
        if not self.ajustado_:
            raise RuntimeError("Chame fit antes de detect.")
        M, nomes, indice = self._matriz(X, ajustando=False)
        norm = self._normalizar(self._scores_brutos(M))
        unificado = self._unificar(norm)
        registros = pd.DataFrame({f"score_{m}": norm[m] for m in METODOS}, index=indice)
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

        return ResultadoDeteccao(registros=registros, limiar=self.limiar_,
                                 colunas=analisar_colunas(M, nomes, alpha=self.alpha, correcao=self.correcao),
                                 arredondamento=arredondamento, pesos=dict(self.pesos_))

    def report(self, resultado: ResultadoDeteccao, caminho: str, titulo: str = "Relatório FakeNumDetect",
               descricao_dados: Optional[str] = None) -> str:
        """Gera o relatorio HTML do resultado de detect e devolve o caminho.
        A consistencia do arredondamento fica so no objeto de resultado."""
        return gerar_relatorio_html(caminho, titulo=titulo,
                                    scores_registros=resultado.registros["score_unificado"].to_numpy(),
                                    limiar_registros=resultado.limiar,
                                    ids_registros=list(resultado.registros.index),
                                    analise_colunas=resultado.colunas, descricao_dados=descricao_dados)
