# FakeNumDetect

**FakeNumDetect** é uma biblioteca Python, em desenvolvimento, para apontar **indícios** de dados numéricos fabricados ou manipulados, combinando testes estatísticos de forense numérica e modelos de Machine Learning.

Projeto de Trabalho de Conclusão de Curso (TCC2, SENAC). O TCC1 definiu a proposta e a fundamentação; o TCC2 é a etapa de implementação e validação experimental.

> **Importante:** um resultado "suspeito" da FakeNumDetect é um indício estatístico que merece investigação, e não uma prova de fraude ou fabricação.

## Status do projeto

**Em desenvolvimento.** o que ja tem hoje:

| Parte | Situação |
|---|---|
| Testes estatísticos: Benford (1º e 2º dígito), GRIM, SPRITE, entropia de Shannon, terminação de dígitos | ✅ implementados e testados |
| Machine Learning: Isolation Forest e Sparse Autoencoder | ✅ implementados, calibrados e avaliados em 4 datasets reais |
| Score de suspeição unificado por registro (0 a 100, pesos calibrados por regressão logística L2) | ✅ implementado (combina Isolation Forest, Sparse Autoencoder e Benford) |
| Análise por coluna com correção de múltiplas comparações (Bonferroni e Benjamini-Hochberg) | ✅ implementada |
| Avaliação: métricas, validação cruzada, Wilcoxon, bootstrap, Friedman | ✅ implementada |
| Relatório em HTML com gráficos (registros e colunas) | ✅ implementado; o PDF é gerado pelo "Imprimir > Salvar como PDF" do navegador |
| API única no estilo scikit-learn (`fit`/`detect`/`report`) | ❌ não implementada; hoje cada módulo é usado pelas suas próprias funções |
| Publicação no PyPI | ❌ não iniciada |

## Como a biblioteca analisa os dados

A FakeNumDetect trabalha em **dois níveis**:

1. **Por registro (linha):** o score de suspeição unificado combina Isolation Forest, Sparse Autoencoder e um score de Benford por registro. Responde *quais linhas* são suspeitas.
2. **Por coluna:** Benford e terminação de dígitos são aplicados a cada coluna, com correção para múltiplas comparações. Responde *quais colunas* parecem ter valores fabricados.

GRIM e SPRITE ficam disponíveis como funções independentes: eles verificam médias e desvios-padrão **reportados** (por exemplo, numa tabela de um artigo), e não dados brutos.

## Estrutura do repositório

```
FakeNumDetect/
├── fakenumdetect/            # código-fonte da biblioteca
│   ├── estatisticas/         # Benford, GRIM, SPRITE, Shannon, terminação de dígitos, análise por coluna
│   ├── ml/                   # Isolation Forest e Sparse Autoencoder
│   ├── preprocessamento/     # DatasetBundle, divisões treino/validação/teste, k-fold, carregadores dos datasets
│   ├── pontuacao/            # score de suspeição unificado e ensembles
│   ├── avaliacao/            # métricas, comparação estatística, correção de múltiplas comparações
│   ├── relatorio/            # geração do relatório em HTML
│   ├── scoring/              # pacote vazio legado (substituído por pontuacao/)
│   └── report/               # pacote vazio legado (substituído por relatorio/)
├── tests/                    # testes automatizados (pytest), com dados reais em tests/fixtures/
├── experiments/              # scripts que reproduzem os experimentos do TCC2
├── results/                  # resultados dos experimentos (.jsonl)
├── requirements.txt
└── README.md
```

As pastas `datasets/` e `models/` existem localmente e ficam fora do Git.

## Instalação (ambiente de desenvolvimento)

Requer Python 3.10 ou superior (desenvolvido com 3.13).

```bash
git clone https://github.com/GiPaiva/FakeNumDetect.git
cd FakeNumDetect
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Para rodar os testes:

```bash
python -m pytest -q
```

## Exemplos de uso

Os exemplos usam arquivos reais que já estão em `tests/fixtures/`.

### Teste de Benford em uma coluna

```python
import numpy as np
from fakenumdetect.estatisticas.ModuleBenford import analyze_first_digit

dados = np.load("tests/fixtures/jarfraud_colunas_amostra.npz")
vendas = dados["X"][:, list(dados["feature_names"]).index("sale")]

r = analyze_first_digit(vendas)
print(r["p_value"], r["mad"], r["conformity"])   # p ~0.09, MAD ~0.0035, "close conformity"
```

### Análise por coluna com correção de múltiplas comparações

```python
import numpy as np
from fakenumdetect.estatisticas.ModuleAnaliseColunas import analisar_colunas

dados = np.load("tests/fixtures/jarfraud_colunas_amostra.npz")
r = analisar_colunas(dados["X"], list(dados["feature_names"]), correcao="bh")

print(r["colunas_suspeitas"])        # [] : dados contábeis reais seguem Benford
for c in r["colunas"]:
    print(c["nome"], c["benford"]["conformidade"], c["suspeita"])
```

Por padrão, uma coluna só é sinalizada quando o p-valor corrigido é significativo **e** o MAD indica desvio relevante (faixas de Nigrini). Isso evita sinalizar colunas genuínas em amostras grandes, onde o qui-quadrado rejeita desvios minúsculos. Cada teste só é aplicado quando faz sentido para a coluna (por exemplo, Benford exige valores que cubram pelo menos duas ordens de grandeza).

### Score de suspeição de um registro com Isolation Forest

```python
from fakenumdetect.preprocessamento.ModuleLoaderADBench import load_adbench
from fakenumdetect.ml.ModuleIsolationForest import calibrate_isolation_forest, raw_suspicion_score

bundle = load_adbench("tests/fixtures/4_breastw.npz")
modelo = calibrate_isolation_forest(bundle.X_train, bundle.X_val)["model"]
scores = raw_suspicion_score(modelo, bundle.X_test)   # quanto maior, mais suspeito
```

O fluxo completo do score unificado (normalização de cada técnica para 0 a 100, calibração de pesos e limiar) está em `experiments/run_kfold_comparacao.py`.

### Relatório em HTML

```python
import numpy as np
from fakenumdetect.estatisticas.ModuleAnaliseColunas import analisar_colunas
from fakenumdetect.relatorio.ModuleRelatorio import gerar_relatorio_html

dados = np.load("tests/fixtures/jarfraud_colunas_amostra.npz")
analise = analisar_colunas(dados["X"], list(dados["feature_names"]))
gerar_relatorio_html("relatorio.html", analise_colunas=analise)
```

O relatório também aceita o score unificado de cada registro (`scores_registros`, escala 0 a 100) e o limiar (`limiar_registros`). O resultado é um único arquivo HTML, com os gráficos embutidos, que abre em qualquer navegador. Para ver o fluxo inteiro sobre um dataset real (treinar os modelos, calcular o score, analisar as colunas e gerar o relatório):

```bash
python experiments/run_relatorio_exemplo.py 4_breastw
```

O relatório é salvo em `results/relatorios/`.

## Datasets usados nos experimentos

| Dataset | Origem | Onde fica |
|---|---|---|
| `4_breastw` | ADBench (Han et al., 2022) | `tests/fixtures/4_breastw.npz` |
| `AcademicAnomaly` | macrOData | `tests/fixtures/AcademicAnomaly.npz` |
| FakeData | Bradshaw e Payne (2021), GitHub MSBradshaw/FakeData | baixado para a pasta temporária do sistema |
| JarFraud | Bao et al. (2020), GitHub JarFraud/FraudDetection | baixado para a pasta temporária do sistema |

FakeData e JarFraud são baixados das fontes oficiais com:

```bash
python experiments/run_comparacao_estatistica.py fakedata_real_experiment
python experiments/run_comparacao_estatistica.py jarfraud_full_experiment_clean
```

## Reproduzindo os experimentos

Os scripts gravam resultados em `results/*.jsonl` **acrescentando linhas**. Para refazer um experimento do zero, apague antes o `.jsonl` correspondente. A ordem importa, porque alguns scripts leem resultados de outros:

1. Divisão única: `run_isolation_forest_<dataset>.py` e `run_autoencoder_<dataset>.py`
2. Escolha da esparsidade do autoencoder: `run_escolha_esparsidade.py <dataset>`
3. Validação cruzada: `run_kfold_comparacao.py <dataset>` para os 4 datasets e depois `run_kfold_comparacao.py friedman`
4. Sensibilidade (usam os pesos do passo 3): `run_sensibilidade_pesos.py <dataset>` e `run_sensibilidade_limiar.py <dataset>`
5. Análise por coluna: `run_analise_colunas.py descritivo` e `run_analise_colunas.py injecao`
6. Relatório de exemplo (usa os pesos do passo 3): `run_relatorio_exemplo.py <dataset>`

Os nomes de dataset aceitos são `4_breastw`, `AcademicAnomaly`, `fakedata_real_experiment` e `jarfraud_full_experiment_clean`.

## Principais resultados até agora

- Nenhuma técnica isolada funciona bem em todos os domínios: o F1 médio da melhor técnica vai de cerca de 0,93 (breastw) a 0,03 (JarFraud).
- O score unificado ponderado teve o maior F1 médio em 2 dos 4 datasets e empatou com a melhor técnica em um terceiro, mas **não superou a melhor técnica individual com significância estatística** em nenhum deles. A hipótese central do TCC recebe apoio parcial, e não confirmação.
- A forma de combinar importa: a média ponderada com pesos calibrados foi melhor que a média simples em todos os datasets.
- Na análise por coluna, as regras de aplicabilidade evitam que 100% das colunas sejam sinalizadas por serem de um tipo inadequado, e o critério combinado de p-valor e MAD reduz os falsos positivos para menos de 10%.

A discussão completa, com tabelas e limitações, está no texto do TCC2.

## Limitações conhecidas

- A análise foi validada em 4 datasets; em nenhum deles há rótulo de fabricação por coluna, então a análise por coluna foi validada com fabricação simulada sobre dados reais.
- Fabricações pequenas (poucos por cento dos valores de uma coluna) são difíceis de detectar pelos testes de dígitos.
- Uma coluna inteiramente inventada com valores uniformes pode ser declarada "não aplicável" para Benford e escapar da análise por coluna.
- Os hiperparâmetros dos modelos foram calibrados uma vez e reutilizados em todos os folds da validação cruzada.

## Autora

Giovanna Paiva Alves. Desenvolvido como Trabalho de Conclusão de Curso no SENAC.

## Licença

MIT. Veja o arquivo `LICENSE`.
