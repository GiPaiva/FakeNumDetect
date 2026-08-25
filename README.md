# FakeNumDetect

**FakeNumDetect** é uma biblioteca Python em desenvolvimento para a detecção de possíveis dados numéricos fabricados, combinando métodos estatísticos e técnicas de Machine Learning.

Este projeto é o Trabalho de Conclusão de Curso (TCC2), que dá continuidade à fundamentação teórica e revisão de literatura desenvolvidas no TCC1.

## Status do projeto

🚧 **Em desenvolvimento inicial.** Neste momento o repositório contém apenas a estrutura base do projeto. Nenhum módulo de detecção, estatístico ou de Machine Learning está implementado ainda.

## Objetivo

O objetivo da FakeNumDetect é oferecer uma ferramenta que analise conjuntos de dados numéricos e aponte indícios estatísticos de possível fabricação ou manipulação, combinando:

- **Métodos estatísticos** de detecção de anomalias em dados numéricos (ex.: Lei de Benford, testes de consistência como GRIM/SPRITE).
- **Modelos de Machine Learning** para detecção de padrões anômalos (ex.: Isolation Forest, autoencoders).
- Um **score de suspeição unificado**, combinando as diferentes evidências estatísticas e de ML em uma única métrica interpretável.

## Estrutura do repositório

```
FakeNumDetect/
├── fakenumdetect/       # código-fonte da biblioteca
│   ├── statistical/     # métodos estatísticos de detecção
│   ├── ml/               # modelos de Machine Learning
│   ├── preprocessing/    # preparação e limpeza dos dados de entrada
│   ├── scoring/           # cálculo do score de suspeição unificado
│   ├── evaluation/        # métricas de avaliação dos resultados
│   └── report/             # geração de relatórios de saída
├── tests/                # testes automatizados
├── datasets/              # dados utilizados em treino/teste (não versionados)
├── models/                 # modelos treinados (não versionados)
├── notebooks/               # experimentos e prototipagem exploratória
└── README.md
```

## Instalação (ambiente de desenvolvimento)

```bash
git clone https://github.com/<seu-usuario>/FakeNumDetect.git
cd FakeNumDetect
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> A biblioteca ainda não possui uma API pública de uso, pois está em fase inicial de implementação.

## Metodologia (resumo)

O projeto combina abordagens complementares de detecção de dados fabricados:

- Testes estatísticos clássicos de consistência numérica (ex.: Lei de Benford, GRIM, SPRITE).
- Modelos de aprendizado de máquina para detecção de anomalias (ex.: Isolation Forest, autoencoders).
- Integração dessas evidências em um score único de suspeição, avaliado sobre conjuntos de dados de teste.

Detalhes metodológicos completos estão documentados no TCC1 e serão referenciados progressivamente conforme os módulos forem implementados.

## Autor
Giovanna Paiva Alves
Desenvolvido como Trabalho de Conclusão de Curso.