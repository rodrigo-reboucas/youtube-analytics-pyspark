# Views não são engajamento

Pipeline em PySpark (bronze → silver → gold) sobre 1.869 vídeos e 18.159 comentários do YouTube, para responder: **quais temas geram mais engajamento proporcional às visualizações?**

## Resultado

- **game development lidera, com 4,5%** de engajamento mediano, seguido de trolling (4,3%) e SAT (4,0%).
- **O tema mais visto não é o mais engajado:** mrbeast é o 1º em views e o 8º em engajamento. animals é o 4º em views e o último entre os 25 temas do ranking (0,75%).
- Nos 25 temas, views e engajamento medianos têm **correlação de Spearman de -0,52**.
- **A idade do vídeo engana:** crypto seria o 1º (8,5%), mas só 2 dos 50 vídeos têm 30 dias ou mais. Por isso ficou fora do ranking.
- Nos comentários, cnn tem **55% de negativos** e lofi, **2%**.

**Recomendação:** para comparar temas, use a taxa mediana de vídeos com idade parecida, não o total de interações.

## Demo

**Acesse: [rodrigo-reboucas-youtube-analytics-pyspark.streamlit.app](https://rodrigo-reboucas-youtube-analytics-pyspark.streamlit.app/)**

App em Streamlit e Plotly com o ranking de engajamento por tema, o sentimento dos comentários, os vídeos mais engajados e a comparação dos modelos.

## Dados

[YouTube Statistics](https://www.kaggle.com/datasets/advaypatil/youtube-statistics), de Advay Patil (Kaggle, CC0). Vídeos publicados entre jul/2007 e ago/2022. O repositório guarda só a camada gold.

## Decisões

1. **Engajamento = (likes + comentários) / views.** Somar as três métricas só repetiria o ranking de views.
2. **Mediana por vídeo**, para um viral não definir o tema.
3. **30+ dias e 20+ vídeos por tema** no ranking: ficam 25 dos 41 temas.
4. **`-1` é métrica oculta**, segundo a fonte. Vira nulo, não zero: 1.858 vídeos têm taxa válida.
5. **`long` nas métricas:** um vídeo tem 4,03 bilhões de views e não cabe em `int`.
6. **CSV com `multiLine` e `escape`:** 2.918 comentários têm quebra de linha. Sem isso, viram linhas falsas.
7. **12 vídeos repetidos em dois temas**, alguns com métricas diferentes: fica a linha com mais views.

## Modelo

Estima `log(1 + comentários)`. Média de 5 divisões 80/20, com o ajuste feito só no treino:

| Modelo | RMSE | R² |
|---|---|---|
| Média (baseline) | 2,112 | -0,005 |
| Views | 1,153 | 0,700 |
| Views + likes + idade + tema | 0,806 | 0,853 |

É associação, não causa: likes e comentários acontecem juntos, então o modelo não serve para prever antes de publicar.

## Limitações

- São de 15 a 50 vídeos por tema, escolhidos pela fonte. A amostra não representa o YouTube.
- Os comentários são os cerca de 10 mais relevantes de cada vídeo, e o rótulo de sentimento vem da fonte, sem validação.
- A data de coleta não é informada. Assumi 25/08/2022, o dia seguinte ao vídeo mais recente.
- A diferença entre temas vizinhos no ranking não foi testada estatisticamente.

## Como rodar

App:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Pipeline e testes (Python 3.11 e Java 17):

```bash
pip install -r requirements.txt -r requirements-pipeline.txt
python scripts/download.py
PYTHONPATH=src python -m ytpipe.run
pytest
```

**Ferramentas:** PySpark, Spark ML, pytest, Streamlit, Plotly.
