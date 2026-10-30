"""
run_mitigacao_contaminacao_ae.py

Mitigacao da contaminacao do treino do Sparse Autoencoder, prevista no
TCC1 para quando a queda de F1 com 5% de contaminacao passasse de 10%
(acionada no AcademicAnomaly, ver run_sensibilidade_contaminacao_ae.py).

Estrategias do TCC1:
  (i)   validacao cruzada estratificada com folds de treino so com dados
        verificados como genuinos: ja e o desenho semi-supervisionado de
        generate_kfold_semi_supervised; nao mitiga contaminacao DESCONHECIDA
        (que e o problema medido), por isso nao entra aqui;
  (ii)  regularizacao adicional: dropout 0,2 e/ou weight decay 1e-3 (a
        configuracao original usa dropout 0 e weight decay 1e-5);
  (iii) ensemble de 5 autoencoders, cada um em 50% do treino, votacao
        majoritaria (treinar_ensemble_autoencoders).
Estrategia adicional, fora do TCC1, avaliada depois das tres acima:
  (iv)  aparamento iterativo do treino (treinar_autoencoder_aparado):
        treina, remove do treino os registros com erro acima de mediana
        + 3 MAD dos erros do PROPRIO treino, retreina, ate nada ser
        removido ou ate 5 treinos. Mesmo criterio de sucesso.

Mesmo laco de injecao, pools, sementes e niveis do experimento de
contaminacao (avaliar_contaminacao), para comparacao direta.
Todas as configuracoes sao reportadas; nenhuma e escolhida pelo teste.

Criterio de sucesso (definido ANTES de rodar): com 5% de contaminacao, F1
no maximo 10% abaixo do F1 do AE ORIGINAL sem contaminacao. Comparar com a
propria linha de base de cada estrategia esconderia o custo da
regularizacao no caso limpo.

Datasets: AcademicAnomaly (o que acionou o criterio) e 4_breastw
(controle: a mitigacao nao pode piorar um caso ja robusto). FakeData e
JarFraud ficam fora: o experimento original foi inconclusivo neles
(treino de 20 registros; contaminacao efetiva de 0,6%).

Uso:
    python experiments/run_mitigacao_contaminacao_ae.py <nome_dataset> [estrategia ...]
Com estrategias informadas, so elas sao gravadas; o AE original roda
sempre (e a referencia do criterio), mas nao e gravado de novo.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from run_sensibilidade_pesos import CONFIGS
from run_sensibilidade_contaminacao_ae import avaliar_contaminacao, _ae_unico, LIMIAR_MITIGACAO
from fakenumdetect.ml.ModuleAutoencoder import (treinar_ensemble_autoencoders, pontuar_ensemble_autoencoders,
                                                treinar_autoencoder_aparado, reconstruction_error,
                                                determine_threshold_mad)
from fakenumdetect.avaliacao.ModuleMetricas import append_result_to_jsonl

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "results", "results_mitigacao_contaminacao_ae.jsonl")
DATASETS = ("4_breastw", "AcademicAnomaly")
N_MODELOS, FRACAO = 5, 0.5
MAX_RODADAS = 5


def _ensemble(X_tr_s, X_val_s, X_te_s, config):
    ens = treinar_ensemble_autoencoders(X_tr_s, X_val_s, param_grid=config["ae_param_grid"],
                                        n_modelos=N_MODELOS, fracao=FRACAO, epochs=config["ae_epochs"],
                                        patience=config["ae_patience"], sparsity_lambda=config["ae_sparsity_lambda"])
    r = pontuar_ensemble_autoencoders(ens, X_te_s)
    # votos >= maioria  <=>  votos > n_modelos / 2
    return r["votos"], N_MODELOS // 2 + 1, r["score"]


def _aparado(X_tr_s, X_val_s, X_te_s, config):
    r = treinar_autoencoder_aparado(X_tr_s, X_val_s, param_grid=config["ae_param_grid"], epochs=config["ae_epochs"],
                                    patience=config["ae_patience"], sparsity_lambda=config["ae_sparsity_lambda"],
                                    k_mad=3.0, max_rodadas=MAX_RODADAS)
    erro = reconstruction_error(r["model"], X_te_s)
    print(f"    aparamento: removidos por rodada {r['removidos_por_rodada']} "
          f"({len(X_tr_s) - len(r['mantidos'])} de {len(X_tr_s)}), parada={r['parada']}")
    return erro, determine_threshold_mad(r["model"], X_val_s, k=3.0), erro


def _com_grid(config, **extra):
    return {**config, "ae_param_grid": {**config["ae_param_grid"], **{k: [v] for k, v in extra.items()}}}


def estrategias(config):
    return [
        ("ae_original", "AE original", _ae_unico, config),
        ("reg_dropout", "(ii) dropout 0,2", _ae_unico, _com_grid(config, dropout=0.2)),
        ("reg_weight_decay", "(ii) weight decay 1e-3", _ae_unico, _com_grid(config, weight_decay=1e-3)),
        ("reg_dropout_wd", "(ii) dropout 0,2 + weight decay 1e-3", _ae_unico,
         _com_grid(config, dropout=0.2, weight_decay=1e-3)),
        ("ensemble", f"(iii) ensemble {N_MODELOS} AEs x {FRACAO:.0%} do treino", _ensemble, config),
        ("aparamento", f"(iv) aparamento iterativo (3 MAD, ate {MAX_RODADAS} treinos)", _aparado, config),
    ]


def rodar_dataset(nome_dataset, so=None):
    if nome_dataset not in DATASETS:
        raise SystemExit(f"Dataset fora do desenho deste experimento: {nome_dataset}. Use: {', '.join(DATASETS)}")
    todas = estrategias(CONFIGS[nome_dataset])
    if so:
        desconhecidas = set(so) - {e[0] for e in todas}
        if desconhecidas:
            raise SystemExit(f"Estrategias desconhecidas: {sorted(desconhecidas)}")
        todas = [e for e in todas if e[0] == "ae_original" or e[0] in so]
    resultados = []
    for chave, rotulo, fn, config in todas:
        print(f"\n== {rotulo}")
        r = avaliar_contaminacao(nome_dataset, treinar_e_pontuar=fn, config=config, rotulo=f"[{chave}] ")
        resultados.append((chave, rotulo, config, r))

    f1_original_0 = resultados[0][3]["niveis"][0]["f1_medio"]
    print(f"\n{nome_dataset}: F1 do AE original sem contaminacao = {f1_original_0:.3f}")
    for chave, rotulo, config, r in resultados:
        f1_5 = next(n["f1_medio"] for n in r["niveis"] if n["contaminacao"] == 0.05)
        queda_vs_original = (f1_original_0 - f1_5) / f1_original_0
        sucesso = bool(queda_vs_original <= LIMIAR_MITIGACAO)
        print(f"  {rotulo:42s} F1 0%={r['niveis'][0]['f1_medio']:.3f} 5%={f1_5:.3f} "
              f"20%={r['niveis'][-1]['f1_medio']:.3f} | queda 5% vs original {100 * queda_vs_original:+.1f}% "
              f"-> {'MITIGA' if sucesso else 'nao mitiga'}")
        if so and chave not in so:
            continue
        append_result_to_jsonl(RESULTS_PATH, {
            "tipo": "mitigacao_contaminacao_ae", "estrategia": chave, "descricao": rotulo,
            "ae_param_grid": config["ae_param_grid"],
            "ensemble": {"n_modelos": N_MODELOS, "fracao": FRACAO} if chave == "ensemble" else None,
            **({"aparamento": {"k_mad": 3.0, "max_rodadas": MAX_RODADAS}} if chave == "aparamento" else {}),
            **r, "f1_original_sem_contaminacao": f1_original_0,
            "queda_5pct_vs_original": float(queda_vs_original), "mitiga_criterio_tcc1": sucesso,
        })


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    rodar_dataset(sys.argv[1], so=sys.argv[2:])
