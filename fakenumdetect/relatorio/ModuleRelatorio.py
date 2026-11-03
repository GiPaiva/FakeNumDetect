"""
ModuleRelatorio.py

Gera o relatorio forense da FakeNumDetect em HTML (objetivo especifico do
TCC1: relatorio com visualizacoes para quem nao e especialista em
estatistica).

O relatorio junta os DOIS niveis de analise da biblioteca:
  - por registro: score de suspeicao unificado (0-100) de cada linha,
    com histograma e a lista dos registros mais suspeitos;
  - por coluna: resultado de `ModuleAnaliseColunas.analisar_colunas`
    (Benford, Terminacao, Shannon, correcao de multiplas comparacoes),
    com o grafico de digitos das colunas suspeitas.
Qualquer um dos dois pode ser omitido.

DECISOES (KISS, desvios declarados do TCC1):
  - Jinja2 + Matplotlib; os graficos sao embutidos no proprio HTML (PNG
    em base64), entao o relatorio e UM arquivo autocontido, que abre em
    qualquer navegador sem internet.
  - Plotly (graficos interativos) nao foi usado: aumenta muito o arquivo
    e nao acrescenta informacao a um relatorio estatico.
  - PDF: o TCC1 previa WeasyPrint, que no Windows exige bibliotecas
    nativas (GTK/Pango) fora do pip. O CSS do relatorio e preparado para
    impressao, e o PDF e gerado pelo "Imprimir > Salvar como PDF" do
    navegador.

O texto do relatorio reforca que "suspeito" e um INDICIO que merece
investigacao, e nao prova de fraude ou fabricacao (TCC2, secao sobre
tipos de dados).
"""

import base64
import io
import re
from collections import Counter
from datetime import datetime
from typing import Optional, Sequence

# Figure direto (sem pyplot): gera as imagens sem abrir janela e sem trocar
# o backend global do matplotlib, o que afetaria os graficos de quem usa a
# biblioteca num notebook.
from matplotlib.figure import Figure
import numpy as np
from jinja2 import Environment

from fakenumdetect.estatisticas.ModuleBenford import benford_first_digit_probs
from fakenumdetect.estatisticas.ModuleAnaliseColunas import LIMIAR_MAD

MAX_GRAFICOS_COLUNAS = 6
NOMES_TECNICAS = {"isolation_forest": "Isolation Forest", "autoencoder": "Autoencoder", "benford": "Benford"}
MAX_NOMES_NAO_TESTADAS = 30
COR_OBSERVADO = "#1f4e79"
COR_ESPERADO = "#e07b00"


def _figura_para_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _grafico_scores(scores: np.ndarray, limiar: float) -> str:
    fig = Figure(figsize=(7, 3))
    ax = fig.subplots()
    ax.hist(scores, bins=np.linspace(0, 100, 41), color=COR_OBSERVADO)
    ax.axvline(limiar, color=COR_ESPERADO, linewidth=2, label=f"limiar = {limiar:.1f}")
    ax.set_xlabel("score de suspeição (0 a 100)")
    ax.set_ylabel("registros")
    ax.set_xlim(0, 100)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _figura_para_base64(fig)


def _grafico_benford(nome: str, probs_observadas: Sequence[float]) -> str:
    digitos = np.arange(1, 10)
    fig = Figure(figsize=(4.2, 2.6))
    ax = fig.subplots()
    ax.bar(digitos - 0.2, probs_observadas, width=0.4, color=COR_OBSERVADO, label="observado")
    ax.bar(digitos + 0.2, benford_first_digit_probs(), width=0.4, color=COR_ESPERADO, label="esperado (Benford)")
    ax.set_xticks(digitos)
    ax.set_xlabel("primeiro dígito")
    ax.set_ylabel("proporção")
    ax.set_title(nome, fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return _figura_para_base64(fig)


def _legenda_digitos(desviantes) -> str:
    """Frase com os digitos que a estatistica Z apontou, ex.:
    'Dígitos fora do esperado: 1 (falta), 5 (excesso).'"""
    if not desviantes:
        return "Nenhum dígito isolado ficou fora do esperado pela estatística Z."
    return "Dígitos fora do esperado: " + ", ".join(f"{d['digito']} ({d['direcao']})" for d in desviantes) + "."


def _motivo_generico(motivo: str) -> str:
    """Tira do motivo os numeros especificos de cada coluna, para agrupar
    motivos iguais: 'cobre só 1.8 ordens de grandeza (mínimo 2.0)' vira
    'cobre poucas ordens de grandeza'."""
    motivo = re.sub(r"\s*\([^)]*\)$", "", motivo)
    return re.sub(r"só [\d.]+ ordens", "poucas ordens", motivo)


def _fmt(x, casas=4):
    if x is None:
        return ""
    if isinstance(x, float) and x < 10 ** (-casas) and x > 0:
        return f"{x:.1e}"
    return f"{x:.{casas}f}"


TEMPLATE = """<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>{{ titulo }}</title>
<style>
  body { font-family: Arial, Helvetica, sans-serif; color: #222; max-width: 960px; margin: 24px auto; padding: 0 16px; line-height: 1.45; }
  h1 { font-size: 1.6em; margin-bottom: 4px; }
  h2 { font-size: 1.25em; border-bottom: 2px solid #1f4e79; padding-bottom: 4px; margin-top: 32px; }
  .sub { color: #555; margin-top: 0; }
  .aviso { background: #fff4e5; border-left: 4px solid #e07b00; padding: 10px 14px; margin: 16px 0; }
  .cartoes { display: flex; flex-wrap: wrap; gap: 12px; margin: 16px 0; }
  .cartao { flex: 1 1 180px; border: 1px solid #ccd; border-radius: 6px; padding: 10px 14px; }
  .cartao .valor { font-size: 1.6em; font-weight: bold; color: #1f4e79; }
  table { border-collapse: collapse; width: 100%; font-size: 0.88em; margin: 8px 0 16px; }
  th, td { border: 1px solid #ccd; padding: 4px 6px; text-align: left; }
  th { background: #eef2f7; }
  tr.suspeita td { background: #fdecea; font-weight: bold; }
  .graficos { display: flex; flex-wrap: wrap; gap: 8px; }
  .nota { color: #555; font-size: 0.88em; }
  img { max-width: 100%; }
  .rolagem { overflow-x: auto; }
  .graficos figure { margin: 0; max-width: 420px; }
  .graficos figcaption { font-size: 0.85em; color: #555; }
  @media print { body { margin: 0; } h2, table, .graficos figure { break-inside: avoid; } }
</style>
</head>
<body>
<h1>{{ titulo }}</h1>
<p class="sub">Gerado em {{ data }} pela FakeNumDetect{% if descricao_dados %} · {{ descricao_dados }}{% endif %}</p>

<div class="aviso"><strong>Como ler este relatório.</strong> Um registro ou uma coluna marcados como <em>suspeitos</em>
apresentam um desvio estatístico que merece investigação. Isso <strong>não é prova</strong> de fraude ou de fabricação:
o desvio pode ter causas legítimas, como erros de registro, eventos raros ou características próprias do dado.</div>

<div class="cartoes">
{% if registros %}
  <div class="cartao"><div>Registros analisados</div><div class="valor">{{ registros.n }}</div></div>
  <div class="cartao"><div>Registros suspeitos</div><div class="valor">{{ registros.n_suspeitos }}</div><div class="nota">{{ registros.pct_suspeitos }} do total</div></div>
{% endif %}
{% if colunas %}
  <div class="cartao"><div>Colunas testadas</div><div class="valor">{{ colunas.n_testadas }} de {{ colunas.n }}</div></div>
  <div class="cartao"><div>Colunas suspeitas</div><div class="valor">{{ colunas.n_suspeitas }}</div></div>
{% endif %}
</div>

{% if laudo %}
<h2>Laudo do lote: as sete técnicas</h2>
<p>Cada técnica olhou o lote inteiro do seu jeito e respondeu com uma suspeição de 0 a 100: com que frequência dados
honestos ficariam tão estranhos assim por acaso (100 = quase nunca). Uma técnica que não se aplica a este tipo de dado
não opina, e o motivo aparece. <strong>Juntas</strong> sobe quando qualquer técnica vê um sinal forte (correção de Simes).</p>
<table>
  <tr><th>Técnica</th><th>Olhou</th><th>Suspeição</th><th>Acusa</th><th>Achado ou motivo</th></tr>
  {% for l in laudo.linhas %}
  <tr{% if l.suspeita %} class="suspeita"{% endif %}><td>{% if l.juntas %}<strong>{{ l.tecnica }}</strong>{% else %}{{ l.tecnica }}{% endif %}</td>
    <td>{{ l.olhou }}</td><td>{{ l.suspeicao }}</td><td>{{ l.acusa }}</td><td{% if not l.aplicou %} class="nota"{% endif %}>{{ l.achado }}</td></tr>
  {% endfor %}
</table>
<p class="nota">Régua dos testes de dígitos: confiança na referência {{ laudo.confianca }} de 5
(5 = comparar com os dados de referência; 0 = comparar com a Lei de Benford e com finais uniformes).
Rigor {{ laudo.rigor }} de 5: acusa quando o alarme falso aceito é de até {{ laudo.alpha_pct }}. A suspeição ordena o que
investigar primeiro; não é a probabilidade de fraude.</p>
{% endif %}

{% if registros %}
<h2>1. Análise por registro</h2>
<p>Cada registro recebeu um score de suspeição de 0 a 100, que combina várias técnicas de detecção. Registros com score
igual ou acima do limiar ({{ registros.limiar }}) foram marcados como suspeitos.</p>
{% if tecnicas %}
<p><strong>Técnicas usadas no score:</strong> {{ tecnicas.usadas|join(", ") }}.
{% if tecnicas.colunas_benford %}{% if tecnicas.regras_aplicabilidade %}O Benford usou só as colunas em que ele se aplica: {{ tecnicas.colunas_benford|join(", ") }}.{% else %}O Benford usou todas as colunas, porque a regra de aplicabilidade está desligada (regras_aplicabilidade=False).{% endif %}{% endif %}</p>
{% if tecnicas.excluidas %}<p><strong>Técnicas excluídas</strong>, porque não se aplicam a este tipo de dado:</p>
<ul>{% for e in tecnicas.excluidas %}<li>{{ e.nome }}: {{ e.motivo }}</li>{% endfor %}</ul>{% endif %}
{% endif %}
<img src="data:image/png;base64,{{ registros.grafico }}" alt="Histograma dos scores de suspeição">
<h3>Os {{ registros.top|length }} registros com maior score</h3>
<table>
  <tr><th>Posição</th><th>Registro</th><th>Score</th><th>Suspeito</th></tr>
  {% for r in registros.top %}
  <tr{% if r.suspeito %} class="suspeita"{% endif %}><td>{{ loop.index }}</td><td>{{ r.id }}</td><td>{{ r.score }}</td><td>{{ "sim" if r.suspeito else "não" }}</td></tr>
  {% endfor %}
</table>
{% endif %}

{% if colunas %}
<h2>{{ "2" if registros else "1" }}. Análise por coluna</h2>
<p>Cada coluna foi submetida aos testes de Benford (primeiro dígito) e de terminação de dígitos, quando aplicáveis.
Os p-valores de todos os testes foram corrigidos para múltiplas comparações ({{ colunas.correcao }}, α = {{ colunas.alpha }}).
{% if colunas.criterio == "p_e_mad" %}Um teste só marca a coluna como suspeita quando o p-valor corrigido é significativo
<strong>e</strong> o desvio medido pelo MAD é relevante (Benford: MAD ≥ {{ colunas.limiar_benford }}; terminação: MAD ≥ {{ colunas.limiar_terminacao }}).
{% else %}Critério usado: apenas o p-valor corrigido.{% endif %}</p>

{% if colunas.linhas %}
<div class="rolagem"><table>
  <tr><th>Coluna</th><th>Benford: p ajustado</th><th>Benford: MAD</th><th>Conformidade</th>
      <th>Terminação: p ajustado</th><th>Terminação: MAD</th><th>Excesso de redondos</th><th>Entropia (0 a 1)</th><th>Suspeita</th></tr>
  {% for c in colunas.linhas %}
  <tr{% if c.suspeita %} class="suspeita"{% endif %}>
    <td>{{ c.nome }}</td>
    {% if c.b_aplicavel %}<td>{{ c.b_p }}</td><td>{{ c.b_mad }}</td><td>{{ c.b_conf }}</td>{% else %}<td colspan="3" class="nota">não aplicável: {{ c.b_motivo }}</td>{% endif %}
    {% if c.t_aplicavel %}<td>{{ c.t_p }}</td><td>{{ c.t_mad }}</td><td>{{ c.t_exc }}</td>{% else %}<td colspan="3" class="nota">não aplicável: {{ c.t_motivo }}</td>{% endif %}
    <td>{{ c.entropia }}</td><td>{{ "sim" if c.suspeita else "não" }}</td>
  </tr>
  {% endfor %}
</table></div>
{% else %}<p><strong>Nenhuma coluna pôde ser testada.</strong></p>{% endif %}
{% if colunas.nao_testadas %}
<h3>Colunas não testadas ({{ colunas.nao_testadas }})</h3>
<p>Nenhum dos testes se aplica a estas colunas. Motivos mais comuns:</p>
<ul>{% for m in colunas.motivos %}<li>{{ m.texto }}: {{ m.n }} coluna(s)</li>{% endfor %}</ul>
<p class="nota">Colunas: {{ colunas.nomes_nao_testadas|join(", ") }}{% if colunas.nao_testadas > colunas.nomes_nao_testadas|length %} e mais {{ colunas.nao_testadas - colunas.nomes_nao_testadas|length }}{% endif %}.</p>
{% endif %}
{% if colunas.graficos %}
<h3>Distribuição do primeiro dígito nas colunas suspeitas pelo Benford</h3>
<div class="graficos">{% for g in colunas.graficos %}<figure><img src="data:image/png;base64,{{ g.imagem }}" alt="Gráfico de Benford"><figcaption>{{ g.legenda }}</figcaption></figure>{% endfor %}</div>
<p class="nota">Os dígitos fora do esperado vêm da estatística Z de cada dígito (Nigrini, 2012), com correção de Benjamini-Hochberg entre os 9 dígitos da coluna. Ela mostra onde está o desvio, mas não entra na decisão de suspeita.</p>
{% if colunas.graficos_omitidos %}<p class="nota">{{ colunas.graficos_omitidos }} gráfico(s) omitido(s) para manter o relatório curto.</p>{% endif %}
{% endif %}
<p class="nota">"Não aplicável" significa que o teste não faz sentido para aquele tipo de dado (por exemplo, Benford exige valores que
cubram várias ordens de grandeza). Nesses casos o teste não é feito, em vez de gerar um alarme falso.</p>
{% endif %}

<h2>Limitações</h2>
<ul>
  <li>Os testes de dígitos detectam com dificuldade fabricações que atingem só uma pequena parte dos valores de uma coluna.</li>
  <li>Uma coluna inteiramente inventada com valores uniformes pode ser considerada "não aplicável" para Benford e escapar da análise por coluna.</li>
  <li>O score por registro depende de os modelos terem sido treinados com dados considerados genuínos.</li>
</ul>
</body>
</html>
"""


def gerar_relatorio_html(caminho_saida: str, titulo: str = "Relatório FakeNumDetect",
                         scores_registros=None, limiar_registros: Optional[float] = None,
                         ids_registros: Optional[Sequence] = None, analise_colunas: Optional[dict] = None,
                         top_n: int = 20, descricao_dados: Optional[str] = None,
                         tecnicas: Optional[dict] = None, laudo: Optional[dict] = None) -> str:
    """Gera o relatorio HTML autocontido e o grava em `caminho_saida`.

    `scores_registros`: score de suspeicao unificado (0-100) de cada
    registro, ex.: `unified_score_weighted` ja normalizado. Exige
    `limiar_registros` (ex.: percentil 95 do score na validacao).
    `ids_registros`: identificadores dos registros (padrao: 0, 1, ...).
    `analise_colunas`: saida de `ModuleAnaliseColunas.analisar_colunas`.
    `tecnicas`: tecnicas do score por registro, como em
    ResultadoDeteccao.tecnicas ('usadas', 'excluidas', 'colunas_benford' e
    'regras_aplicabilidade').
    `laudo`: saida de ModuleLaudo.gerar_laudo (ResultadoDeteccao.laudo),
    mostrada como a primeira tabela do relatorio.
    Pelo menos um dos dois niveis precisa ser informado.

    Retorna o caminho do arquivo gerado.
    """
    if scores_registros is None and analise_colunas is None:
        raise ValueError("Informe scores_registros e/ou analise_colunas.")

    registros = None
    if scores_registros is not None:
        scores = np.asarray(scores_registros, dtype=float)
        if scores.ndim != 1 or len(scores) == 0:
            raise ValueError("scores_registros deve ser um vetor nao vazio.")
        if np.any(~np.isfinite(scores)) or scores.min() < 0 or scores.max() > 100:
            raise ValueError("scores_registros deve estar na escala 0-100, sem NaN.")
        if limiar_registros is None:
            raise ValueError("limiar_registros e obrigatorio quando scores_registros e informado.")
        ids = list(ids_registros) if ids_registros is not None else list(range(len(scores)))
        if len(ids) != len(scores):
            raise ValueError("ids_registros deve ter um id por score.")
        suspeito = scores >= limiar_registros
        ordem = np.argsort(-scores, kind="stable")[:top_n]
        registros = {
            "n": len(scores),
            "n_suspeitos": int(suspeito.sum()),
            "pct_suspeitos": f"{100 * suspeito.mean():.1f}%",
            "limiar": f"{limiar_registros:.1f}",
            "grafico": _grafico_scores(scores, limiar_registros),
            "top": [{"id": ids[i], "score": f"{scores[i]:.1f}", "suspeito": bool(suspeito[i])} for i in ordem],
        }

    colunas = None
    if analise_colunas is not None:
        linhas, graficos = [], []
        suspeitas_benford = []
        nao_testadas, motivos = [], Counter()
        for c in analise_colunas["colunas"]:
            b, t = c["benford"], c["terminacao"]
            if not (b["aplicavel"] or t["aplicavel"]):
                # colunas sem nenhum teste viram um resumo, e nao uma linha
                # cada (o FakeData tem 17 mil colunas nao testaveis)
                nao_testadas.append(c["nome"])
                motivos[f"Benford: {_motivo_generico(b['motivo'])}; terminação: {_motivo_generico(t['motivo'])}"] += 1
                continue
            linhas.append({
                "nome": c["nome"], "suspeita": c["suspeita"],
                "b_aplicavel": b["aplicavel"], "b_motivo": b.get("motivo", ""),
                "b_p": _fmt(b.get("p_ajustado")), "b_mad": _fmt(b.get("mad")), "b_conf": b.get("conformidade", ""),
                "t_aplicavel": t["aplicavel"], "t_motivo": t.get("motivo", ""),
                "t_p": _fmt(t.get("p_ajustado")), "t_mad": _fmt(t.get("mad")),
                "t_exc": _fmt(t.get("excesso_redondos"), 3),
                "entropia": _fmt(c["shannon"]["entropia_normalizada"], 3),
            })
            if b.get("sinalizado"):
                suspeitas_benford.append(c)
        for c in suspeitas_benford[:MAX_GRAFICOS_COLUNAS]:
            graficos.append({"imagem": _grafico_benford(c["nome"], c["benford"]["probs_observadas"]),
                             "legenda": _legenda_digitos(c["benford"].get("digitos_desviantes", []))})
        colunas = {
            "n": len(analise_colunas["colunas"]),
            "n_testadas": sum(c["benford"]["aplicavel"] or c["terminacao"]["aplicavel"] for c in analise_colunas["colunas"]),
            "n_suspeitas": len(analise_colunas["colunas_suspeitas"]),
            "correcao": {"bh": "Benjamini-Hochberg", "bonferroni": "Bonferroni", "nenhuma": "sem correção"}[analise_colunas["correcao"]],
            "alpha": analise_colunas["alpha"],
            "criterio": analise_colunas.get("criterio", "p"),
            "limiar_benford": LIMIAR_MAD["benford"],
            "limiar_terminacao": LIMIAR_MAD["terminacao"],
            "linhas": linhas,
            "graficos": graficos,
            "graficos_omitidos": max(0, len(suspeitas_benford) - MAX_GRAFICOS_COLUNAS),
            "nao_testadas": len(nao_testadas),
            "nomes_nao_testadas": nao_testadas[:MAX_NOMES_NAO_TESTADAS],
            "motivos": [{"texto": m, "n": n} for m, n in motivos.most_common()],
        }

    laudo_ctx = None
    if laudo is not None:
        linhas_laudo = []
        for l in laudo["tabela"].to_dict("records"):
            aplicou = bool(l["aplicou"])
            acusa = aplicou and bool(l["acusa"])
            linhas_laudo.append({"tecnica": l["tecnica"], "olhou": l["olhou"], "aplicou": aplicou,
                                 "juntas": l["tecnica"] == "Juntas", "suspeita": acusa,
                                 "acusa": ("sim" if acusa else "não") if aplicou else "",
                                 "suspeicao": f"{l['suspeicao']:.1f}" if aplicou else "", "achado": l["achado"]})
        laudo_ctx = {"linhas": linhas_laudo,
                     "confianca": laudo["confianca_referencia"], "rigor": laudo["rigor"],
                     "alpha_pct": f"{100 * laudo['alpha']:g}%".replace(".", ",")}

    html = Environment(autoescape=True).from_string(TEMPLATE).render(
        titulo=titulo, data=datetime.now().strftime("%d/%m/%Y %H:%M"), descricao_dados=descricao_dados,
        registros=registros, colunas=colunas, laudo=laudo_ctx,
        tecnicas=None if not (tecnicas and registros) else {
            "usadas": [NOMES_TECNICAS.get(m, m) for m in tecnicas.get("usadas", [])],
            "colunas_benford": tecnicas.get("colunas_benford", []),
            "regras_aplicabilidade": tecnicas.get("regras_aplicabilidade", True),
            "excluidas": [{"nome": NOMES_TECNICAS.get(m, m), "motivo": motivo}
                          for m, motivo in tecnicas.get("excluidas", {}).items()],
        },
    )
    with open(caminho_saida, "w", encoding="utf-8") as f:
        f.write(html)
    return caminho_saida
