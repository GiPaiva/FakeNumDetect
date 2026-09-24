"""
ModuleAutoencoder.py

Deteccao de anomalias em dados numericos via Autoencoder (rede neural
treinada para reconstruir os proprios dados de entrada; erro de
reconstrucao alto = provavel anomalia).

Sparse Autoencoder (previsto no TCC1): a esparsidade e uma penalidade L1
sobre as ativacoes da camada latente, controlada por `sparsity_lambda`
em `train_autoencoder`/`calibrate_autoencoder`. Como nao ha anomalia
rotulada no treino/validacao, lambda NAO pode ser escolhido pela menor
perda de validacao (daria sempre 0); `choose_sparsity_lambda` usa a
regra "maior lambda que piora a reconstrucao da validacao em no maximo
10%". Referencia: NG, A. Sparse autoencoder. CS294A Lecture Notes,
Stanford University, 2011.

Arquitetura: proporcional ao numero de features, conforme definido na
Fase 2 (teto de camada para nao estourar memoria/tempo em datasets de
altissima dimensionalidade, ex.: FakeData com ~17k genes):
    encoder = [n_features, min(max(n_features//2, 8), hidden_cap),
                            min(max(n_features//8, 4), hidden_cap)]
    decoder = simetrico

IMPORTANTE - normalizacao e responsabilidade de quem chama:
Ao contrario do Isolation Forest, o Autoencoder EXIGE dados padronizados
(sensivel a escala, por ser treinado por gradiente). Este modulo NAO
padroniza os dados internamente,isso e uma decisao de pre-processamento
(ver Fase 2: normalizar so no treino, aplicar em val/teste). Espera-se que
X_train/X_val/X_test ja cheguem padronizados (ex.: via StandardScaler
ajustado somente no treino) antes de chamar estas funcoes.

Threshold de anomalia: percentil 95 do erro de reconstrucao na validacao
(inliers), conforme definido na Fase 2.

Referencia:
    HINTON, G. E.; SALAKHUTDINOV, R. R. Reducing the Dimensionality of
    Data with Neural Networks. Science, v. 313, n. 5786, p. 504-507, 2006.
"""

import numpy as np
import itertools
import torch
import torch.nn as nn

# Forca padrao da penalidade L1 de esparsidade sobre a camada latente (ver
# `train_autoencoder` e `choose_sparsity_lambda`). 0.01 ficou dentro da
# tolerancia de 10% de `choose_sparsity_lambda` nos 4 datasets reais do
# projeto (results/results_esparsidade_autoencoder.jsonl); nos
# experimentos, cada dataset usa o lambda escolhido pela regra.
DEFAULT_SPARSITY_LAMBDA = 0.01


class Autoencoder(nn.Module):
    """Autoencoder: encoder + decoder simetricos, 2 camadas cada. Vira um
    Sparse Autoencoder quando treinado com `sparsity_lambda > 0` (ver
    `train_autoencoder`), a arquitetura e a mesma, a esparsidade vem da
    penalidade na funcao de perda."""

    def __init__(self, n_features: int, hidden_cap: int = 256, dropout: float = 0.1):
        super().__init__()
        h1 = min(max(n_features // 2, 8), hidden_cap)
        h2 = min(max(n_features // 8, 4), hidden_cap)

        self.encoder = nn.Sequential(
            nn.Linear(n_features, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(h2, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, n_features),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def encode(self, x):
        """Ativacoes da camada latente (saida do encoder, pos-ReLU)."""
        return self.encoder(x)


def build_autoencoder(n_features: int, hidden_cap: int = 256, dropout: float = 0.1,
                       random_state: int = 42) -> Autoencoder:
    """Cria um Autoencoder (ainda nao treinado) para `n_features` colunas."""
    torch.manual_seed(random_state)
    return Autoencoder(n_features, hidden_cap=hidden_cap, dropout=dropout)


def train_autoencoder(model: Autoencoder, X_train, X_val, epochs: int = 100,
                       patience: int = 10, lr: float = 1e-3, weight_decay: float = 1e-5,
                       batch_size: int = 32, random_state: int = 42, verbose: bool = False,
                       sparsity_lambda: float = DEFAULT_SPARSITY_LAMBDA) -> dict:
    """Treina o autoencoder com early stopping na perda de validacao (MSE).

    X_train deve conter SOMENTE inliers (convencao do projeto). X_val e
    usado apenas para early stopping, nunca para atualizar pesos.

    ESPARSIDADE (Sparse Autoencoder, TCC1): com `sparsity_lambda > 0`, a
    perda de treino passa a ser
        MSE(reconstrucao, entrada) + sparsity_lambda * media(|z|)
    onde z sao as ativacoes da camada latente (penalidade L1, uma das
    duas formas citadas no TCC1; a outra, divergencia KL, exige ativacoes
    em [0, 1] e a camada latente aqui usa ReLU). A penalidade empurra a
    maioria das unidades latentes para zero em cada registro.

    O early stopping e o `best_val_loss` usam SO o MSE de reconstrucao na
    validacao (sem a penalidade), para que a perda de validacao continue
    comparavel entre valores diferentes de `sparsity_lambda`.

    Retorna um dict com o modelo treinado (pesos da melhor epoca) e o
    historico de perdas (train/val por epoca).
    """
    if sparsity_lambda < 0:
        raise ValueError("sparsity_lambda deve ser >= 0.")
    torch.manual_seed(random_state)

    X_train_t = torch.tensor(np.asarray(X_train), dtype=torch.float32)
    X_val_t = torch.tensor(np.asarray(X_val), dtype=torch.float32)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    n = len(X_train_t)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        epoch_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            batch = X_train_t[idx]
            optimizer.zero_grad()
            z = model.encode(batch)
            recon = model.decoder(z)
            loss = loss_fn(recon, batch)
            if sparsity_lambda > 0:
                loss = loss + sparsity_lambda * z.abs().mean()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
        epoch_loss /= n

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_val_t), X_val_t).item()

        history["train_loss"].append(epoch_loss)
        history["val_loss"].append(val_loss)
        if verbose:
            print(f"epoch {epoch}: train_loss={epoch_loss:.5f} val_loss={val_loss:.5f}")

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "model": model,
        "history": history,
        "best_val_loss": best_val_loss,
        "epochs_trained": len(history["train_loss"]),
    }


def reconstruction_error(model: Autoencoder, X) -> np.ndarray:
    """Erro de reconstrucao (MSE por amostra),quanto maior, mais anomalo."""
    model.eval()
    X_t = torch.tensor(np.asarray(X), dtype=torch.float32)
    with torch.no_grad():
        recon = model(X_t)
        errors = torch.mean((recon - X_t) ** 2, dim=1).numpy()
    return errors


def latent_sparsity(model: Autoencoder, X, tol: float = 1e-6) -> dict:
    """Mede a esparsidade da camada latente em X.

    Retorna:
      - 'fracao_inativa': fracao das ativacoes latentes (registro x unidade)
        que sao ~zero (<= tol). Quanto maior, mais esparso.
      - 'ativacao_media': media de |z| sobre registros e unidades.
      - 'unidades_mortas': unidades latentes que ficam ~zero em TODOS os
        registros (nao carregam informacao nenhuma).
    """
    model.eval()
    X_t = torch.tensor(np.asarray(X), dtype=torch.float32)
    with torch.no_grad():
        z = model.encode(X_t).abs().numpy()
    inativa = z <= tol
    return {
        "fracao_inativa": float(inativa.mean()),
        "ativacao_media": float(z.mean()),
        "unidades_mortas": int(inativa.all(axis=0).sum()),
        "n_unidades_latentes": int(z.shape[1]),
    }


def anomaly_suspicion_score(model: Autoencoder, X) -> np.ndarray:
    """Erro de reconstrucao normalizado (0 a 1), para fins de
    APRESENTACAO/leitura humana (ex.: mostrar "72% suspeito").

    ATENCAO - NAO USE PARA THRESHOLD+AVALIACAO EM CONJUNTOS DIFERENTES:
    a normalizacao min-max e feita sobre o proprio X, em CADA chamada.
    Calcular um threshold no score normalizado de X_val e aplicar ao
    score normalizado de X_test e um ERRO REAL que ja cometemos neste
    projeto: as duas escalas nao sao comparaveis (F1 caiu de ~0.97 para
    0.43 no breastw por causa disso). Para escolher threshold na
    validacao e aplicar no teste, use SEMPRE `reconstruction_error`
    (score bruto), nunca esta funcao aqui.
    """
    errors = reconstruction_error(model, X)
    min_v, max_v = errors.min(), errors.max()
    if max_v - min_v == 0:
        return np.zeros_like(errors)
    return (errors - min_v) / (max_v - min_v)


def determine_threshold(model: Autoencoder, X_val, percentile: float = 95) -> float:
    """Threshold de anomalia por percentil do erro de reconstrucao bruto
    na validacao (inliers).

    LIMITACAO CONHECIDA (confirmada com dado real, breastw): com val
    pequena (ex.: 89 amostras) e distribuicao de erro de cauda pesada
    mesmo entre inliers, o percentil-95 pode ficar instavel e resultar
    num threshold conservador demais (baixo recall). Ver
    `determine_threshold_mad` como alternativa mais robusta nesses casos.
    """
    errors = reconstruction_error(model, X_val)
    return float(np.percentile(errors, percentile))


def determine_threshold_mad(model: Autoencoder, X_val, k: float = 3.0) -> float:
    """Threshold de anomalia por mediana + k * MAD (desvio absoluto
    mediano, escalado para ser um estimador consistente do desvio-padrao
    sob normalidade: MAD * 1.4826).

    Mais robusto que percentil puro quando a validacao e pequena e/ou a
    distribuicao de erro tem outliers mesmo entre inliers,confirmado
    empiricamente no breastw: k=3 deu F1=0.973 vs F1=0.831 do percentil-95
    (ambos usando o score BRUTO, sem o bug de normalizacao separada).

    k=3 e o padrao (equivalente a ~3 desvios-padrao sob normalidade),
    mas pode ser ajustado por dataset.
    """
    errors = reconstruction_error(model, X_val)
    median = float(np.median(errors))
    mad = float(np.median(np.abs(errors - median)))
    robust_std = mad * 1.4826
    return median + k * robust_std


def calibrate_autoencoder(X_train, X_val, param_grid: dict = None, epochs: int = 100,
                           patience: int = 10, random_state: int = 42,
                           sparsity_lambda: float = DEFAULT_SPARSITY_LAMBDA) -> dict:
    """Grid search NAO-SUPERVISIONADO de hiperparametros do Autoencoder.

    Como treino e validacao so tem inliers (nunca vemos anomalia antes do
    teste), o criterio e a propria PERDA DE VALIDACAO (MSE) alcancada com
    early stopping,menor perda de reconstrucao em dado conhecidamente
    normal = melhor ajuste, sem usar nenhuma label de anomalia. Mesma
    logica do `calibrate_isolation_forest`, adaptada ao autoencoder.

    X_train/X_val devem estar padronizados (fit do scaler so no treino)
    antes de chamar esta funcao,ver aviso no topo do modulo.

    `sparsity_lambda` e FIXO para todas as combinacoes do grid, e NAO deve
    entrar em `param_grid`: como a penalidade de esparsidade sempre piora
    a reconstrucao, escolher lambda pela menor perda de validacao daria
    sempre lambda=0. Use `choose_sparsity_lambda` para escolher lambda.

    Retorna um dict com: 'model' (o melhor modelo, ja treinado), 'params'
    (hiperparametros escolhidos), 'val_loss' (menor perda de validacao
    alcancada).
    """
    if param_grid is None:
        param_grid = {
            "hidden_cap": [64, 128, 256],
            "dropout": [0.0, 0.1, 0.2],
        }

    if "sparsity_lambda" in param_grid:
        raise ValueError(
            "sparsity_lambda nao pode entrar no param_grid (a menor perda de "
            "validacao escolheria sempre 0); use choose_sparsity_lambda."
        )

    keys = list(param_grid.keys())
    value_lists = [param_grid[k] for k in keys]

    best_val_loss = float("inf")
    best_params = None
    best_model = None

    for combo in itertools.product(*value_lists):
        params = dict(zip(keys, combo))
        model = build_autoencoder(
            n_features=np.asarray(X_train).shape[1],
            hidden_cap=params.get("hidden_cap", 256),
            dropout=params.get("dropout", 0.1),
            random_state=random_state,
        )
        result = train_autoencoder(
            model, X_train, X_val, epochs=epochs, patience=patience,
            lr=params.get("lr", 1e-3), batch_size=params.get("batch_size", 32),
            random_state=random_state, sparsity_lambda=sparsity_lambda,
        )
        if result["best_val_loss"] < best_val_loss:
            best_val_loss = result["best_val_loss"]
            best_params = params
            best_model = result["model"]

    return {
        "model": best_model,
        "params": {**best_params, "sparsity_lambda": sparsity_lambda},
        "val_loss": best_val_loss,
    }


def choose_sparsity_lambda(X_train, X_val, params: dict,
                            lambdas=(0.0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0),
                            tolerancia: float = 0.10, epochs: int = 100,
                            patience: int = 10, random_state: int = 42) -> dict:
    """Escolhe a forca da esparsidade SEM usar rotulos de anomalia.

    Regra: o MAIOR lambda cuja perda de reconstrucao na validacao fique no
    maximo `tolerancia` (padrao 10%) acima da perda sem esparsidade
    (lambda=0). Ou seja, a maior esparsidade possivel sem perder mais que
    10% de qualidade de reconstrucao em dados conhecidamente normais.
    Mesma logica "o mais simples dentro da margem" de regras como a do
    1 erro-padrao; nao ha escolha "otima" de lambda sem anomalias
    rotuladas, e a tolerancia de 10% e uma decisao de projeto declarada.

    `params`: hiperparametros de arquitetura ja escolhidos (hidden_cap,
    dropout, batch_size, lr), mantidos fixos enquanto lambda varia.

    Retorna dict com 'sparsity_lambda' escolhido e 'curva' (val_loss e
    esparsidade na validacao para cada lambda testado).
    """
    if tolerancia < 0:
        raise ValueError("tolerancia deve ser >= 0.")
    lambdas = sorted(set(float(l) for l in lambdas) | {0.0})
    curva = []
    for lam in lambdas:
        model = build_autoencoder(
            n_features=np.asarray(X_train).shape[1],
            hidden_cap=params.get("hidden_cap", 256),
            dropout=params.get("dropout", 0.1),
            random_state=random_state,
        )
        result = train_autoencoder(
            model, X_train, X_val, epochs=epochs, patience=patience,
            lr=params.get("lr", 1e-3), batch_size=params.get("batch_size", 32),
            random_state=random_state, sparsity_lambda=lam,
        )
        curva.append({"sparsity_lambda": lam, "val_loss": result["best_val_loss"],
                      **latent_sparsity(result["model"], X_val)})

    limite = curva[0]["val_loss"] * (1.0 + tolerancia)  # curva[0] e lambda=0
    aceitos = [c["sparsity_lambda"] for c in curva if c["val_loss"] <= limite]
    return {"sparsity_lambda": max(aceitos), "curva": curva, "tolerancia": tolerancia}