"""
ModuleAutoencoder.py

Deteccao de anomalias em dados numericos via Autoencoder (rede neural
treinada para reconstruir os proprios dados de entrada; erro de
reconstrucao alto = provavel anomalia).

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


class Autoencoder(nn.Module):
    """Autoencoder simples: encoder + decoder simetricos, 2 camadas cada."""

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


def build_autoencoder(n_features: int, hidden_cap: int = 256, dropout: float = 0.1,
                       random_state: int = 42) -> Autoencoder:
    """Cria um Autoencoder (ainda nao treinado) para `n_features` colunas."""
    torch.manual_seed(random_state)
    return Autoencoder(n_features, hidden_cap=hidden_cap, dropout=dropout)


def train_autoencoder(model: Autoencoder, X_train, X_val, epochs: int = 100,
                       patience: int = 10, lr: float = 1e-3, weight_decay: float = 1e-5,
                       batch_size: int = 32, random_state: int = 42, verbose: bool = False) -> dict:
    """Treina o autoencoder com early stopping na perda de validacao (MSE).

    X_train deve conter SOMENTE inliers (convencao do projeto). X_val e
    usado apenas para early stopping, nunca para atualizar pesos.

    Retorna um dict com o modelo treinado (pesos da melhor epoca) e o
    historico de perdas (train/val por epoca).
    """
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
            recon = model(batch)
            loss = loss_fn(recon, batch)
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
                           patience: int = 10, random_state: int = 42) -> dict:
    """Grid search NAO-SUPERVISIONADO de hiperparametros do Autoencoder.

    Como treino e validacao so tem inliers (nunca vemos anomalia antes do
    teste), o criterio e a propria PERDA DE VALIDACAO (MSE) alcancada com
    early stopping,menor perda de reconstrucao em dado conhecidamente
    normal = melhor ajuste, sem usar nenhuma label de anomalia. Mesma
    logica do `calibrate_isolation_forest`, adaptada ao autoencoder.

    X_train/X_val devem estar padronizados (fit do scaler so no treino)
    antes de chamar esta funcao,ver aviso no topo do modulo.

    Retorna um dict com: 'model' (o melhor modelo, ja treinado), 'params'
    (hiperparametros escolhidos), 'val_loss' (menor perda de validacao
    alcancada).
    """
    if param_grid is None:
        param_grid = {
            "hidden_cap": [64, 128, 256],
            "dropout": [0.0, 0.1, 0.2],
        }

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
            random_state=random_state,
        )
        if result["best_val_loss"] < best_val_loss:
            best_val_loss = result["best_val_loss"]
            best_params = params
            best_model = result["model"]

    return {
        "model": best_model,
        "params": best_params,
        "val_loss": best_val_loss,
    }