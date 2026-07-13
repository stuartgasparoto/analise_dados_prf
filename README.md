# PRF 2025 — Análise e predição da severidade de acidentes

Este repositório reproduz a análise exploratória, os testes de hipóteses e os modelos de machine learning apresentados no relatório técnico do Grupo 8 (ESW-008 — Engenharia da Informação, MBA POLI-USP).

## Escopo do modelo

O modelo **não prevê a ocorrência de acidentes**. Ele classifica a severidade de uma ocorrência registrada em três níveis:

- **Alto:** ao menos uma vítima fatal;
- **Médio:** sem óbito e com ao menos um ferido grave;
- **Baixo:** demais casos.

O cenário principal usa variáveis contextuais e características iniciais da ocorrência. Um cenário secundário, somente com contexto viário/temporal, é avaliado separadamente.

## Dados

1. Baixe `datatran2025.csv` no Portal de Dados Abertos da Polícia Rodoviária Federal.
2. Coloque o arquivo em `data/datatran2025.csv` ou informe outro caminho com `--data`.
3. Confira o SHA-256 esperado:

`bb844d45a07b5b50f5f76011e28f47e370fa6742e9211edac5510dcbe72ce4d8`

Fonte: https://www.gov.br/prf/pt-br/acesso-a-informacao/dados-abertos

O portal da PRF não atribui DOI ao arquivo. A rastreabilidade é feita por URL, nome do arquivo, período, data de acesso e SHA-256. O arquivo `CITATION.cff` permite publicar este pacote no Zenodo e obter um DOI para uma release futura.

## Execução

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python 01_analise_modelagem.py --data data/datatran2025.csv --output outputs
```

## Validação

- Treinamento inicial: janeiro a agosto de 2025;
- Validação de limiar: setembro de 2025;
- Treinamento final: janeiro a setembro de 2025;
- Teste temporal: outubro a dezembro de 2025;
- Semente aleatória: 42.

## Principais artefatos

- `outputs/metricas_modelos.csv`: comparação dos modelos;
- `outputs/previsoes_teste.csv`: classes reais, predições e probabilidades no teste;
- `outputs/modelo_random_forest.joblib`: pré-processador, modelo e limiar operacional;
- `outputs/testes_hipoteses.json`: resultados estatísticos;
- `outputs/manifesto_dados.json`: hash, dimensões, faltantes e versões;
- `outputs/figures/`: gráficos usados no relatório.

## Limitações

A base contém apenas acidentes registrados. Não há observações de trechos/períodos sem acidente nem medidas de exposição ao tráfego. Portanto, não é possível estimar probabilidade de ocorrência ou risco por veículo-quilômetro com este arquivo isoladamente.
