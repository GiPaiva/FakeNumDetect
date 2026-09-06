"""
ModuleLoaderJarFraud.py

Loader para o dataset JarFraud (Bao, Ke, Li, Yu & Zhang, 2020) --
dados contabeis por empresa-ano (COMPUSTAT, 1991-2014), com fraudes
conhecidas (AAER da SEC).

Formato confirmado contra dado real (arquivo original do repositorio
oficial https://github.com/JarFraud/FraudDetection):
    CSV com colunas: fyear, gvkey, p_aaer, misstate (label), 28 itens
    contabeis brutos (act, ap, at, ceq, ...) e 14 indices financeiros
    derivados (dch_wc, ch_rsst, ...).
    misstate: 1 = fraude, 0 = nao-fraude.

IMPORTANTE - colunas excluidas das features por vazamento/identificacao:
    - 'p_aaer': so e preenchido quando ha fraude (NaN para nao-fraude) ->
      seria um preditor trivial do label, teria que ser excluido sempre.
    - 'fyear', 'gvkey': identificadores (ano fiscal, empresa), nao sao
      variaveis contabeis preditivas.

IMPORTANTE - diferenca em relacao ao que foi assumido na Fase 2:
O dataset real NAO fornece medias/desvio-padrao/N ja agregados por
"tabela reportada" (o formato classico que GRIM/SPRITE esperam) -- e
dado bruto por empresa-ano. Para usar GRIM/SPRITE aqui, sera necessario
agregar (ex.: media e DP de uma variavel por empresa, ao longo dos anos
fiscais disponiveis, com N = numero de anos) como uma etapa SEPARADA,
fora deste loader. Isso ainda nao foi implementado -- ver conversa para
decidir a agregacao antes de codar.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from fakenumdetect.preprocessamento.ModuleDatasetBundle import (
    DatasetBundle,
    split_normal_anomaly,
)

LABEL_COLUMN = "misstate"
EXCLUDED_COLUMNS = {"fyear", "gvkey", "p_aaer", LABEL_COLUMN}


def load_jarfraud(path: str, name: Optional[str] = None, ratios=(0.6, 0.2, 0.2),
                   random_state: int = 42, column_config: Optional[dict] = None) -> DatasetBundle:
    """Carrega o CSV do JarFraud e devolve um DatasetBundle padronizado.

    Exclui 'p_aaer' (vazamento de label), 'fyear' e 'gvkey' (identificadores)
    das features. Split 60/20/20 (treino/val so nao-fraude, teste com o
    restante + todas as fraudes), conforme definido na Fase 2.
    """
    df = pd.read_csv(path)

    if LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"Arquivo '{path}' nao esta no formato JarFraud esperado "
            f"(falta a coluna '{LABEL_COLUMN}')."
        )

    y = df[LABEL_COLUMN].astype(int).to_numpy()
    feature_df = df.drop(columns=[c for c in EXCLUDED_COLUMNS if c in df.columns])
    X = feature_df.to_numpy(dtype=float)
    feature_names = feature_df.columns.tolist()

    dataset_name = name or Path(path).stem

    train_idx, val_idx, test_idx = split_normal_anomaly(
        n_samples=len(y), y=y, ratios=ratios, random_state=random_state
    )

    # mantem fyear/gvkey como raw_records, para uso futuro (ex.: agregacao por empresa)
    raw_records = df[[c for c in ("fyear", "gvkey") if c in df.columns]].to_dict("records")

    return DatasetBundle(
        name=dataset_name,
        X=X,
        y=y,
        feature_names=feature_names,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        raw_records=raw_records,
        column_config=column_config,
    )


def aggregate_by_company(path: str, variable: str = "at", min_years: int = 2,
                          decimals: int = 2) -> list:
    """Agrega o JarFraud por empresa (gvkey), gerando um (media, desvio-padrao, N)
    por empresa a partir dos valores de `variable` ao longo dos anos fiscais
    disponiveis -- formato de entrada esperado por GRIM/SPRITE.

    label: 1 se a empresa teve fraude (misstate=1) em QUALQUER ano disponivel,
    0 caso contrario.

    Empresas com menos de `min_years` observacoes sao descartadas (desvio-padrao
    exige pelo menos 2 pontos).

    AVISO METODOLOGICO: GRIM/SPRITE foram concebidos para escalas inteiras
    limitadas (ex.: Likert 1-5). Variaveis contabeis continuas (ex.: 'at' em
    milhoes de dolares) nao tem essa granularidade nem limite superior natural
    -- os parametros `min_val`/`max_val`/decimais do SPRITE precisam ser
    escolhidos com cuidado (ex.: redefinir a unidade de granularidade) antes
    de interpretar o resultado como evidencia de inconsistencia. Isso fica
    para quando o teste for de fato rodado, nao e resolvido por esta funcao.
    """
    df = pd.read_csv(path)

    if variable not in df.columns:
        raise ValueError(f"Coluna '{variable}' nao encontrada em '{path}'.")
    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"Coluna '{LABEL_COLUMN}' nao encontrada em '{path}'.")
    if "gvkey" not in df.columns:
        raise ValueError(f"Coluna 'gvkey' nao encontrada em '{path}'.")

    records = []
    for gvkey, group in df.groupby("gvkey"):
        values = group[variable].dropna()
        n = len(values)
        if n < min_years:
            continue
        mean = float(values.mean())
        sd = float(values.std(ddof=1))
        label = int(group[LABEL_COLUMN].max())
        records.append({
            "gvkey": int(gvkey),
            "variable": variable,
            "n": n,
            "mean_str": f"{mean:.{decimals}f}",
            "sd_str": f"{sd:.{decimals}f}",
            "label": label,
        })
    return records