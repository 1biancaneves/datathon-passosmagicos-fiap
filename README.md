# Passos Mágicos: risco de defasagem escolar

Esse foi meu projeto final da Pós-Tech em Data Analytics da FIAP (Datathon, fase 5). A ideia foi usar os dados da Associação Passos Mágicos para identificar, antes que aconteça, quais alunos estão caminhando para a defasagem escolar, e colocar isso num app que a equipe da associação consiga usar no dia a dia.

Ele é a continuação do que eu comecei no Hackathon Mulheres em Dados 2025, com a mesma base. Na avaliação, tirei 87 de 90.

App: https://datathon-paappsmagicos-fiap.streamlit.app/

## Os dados

Usei a base PEDE de 2022, 2023 e 2024 que a FIAP e a Passos Mágicos disponibilizaram para o Datathon (os alunos já vêm anonimizados). São 3.030 registros de 1.661 alunos, com os indicadores de desempenho acadêmico (IDA), engajamento (IEG), autoavaliação (IAA), psicossocial (IPS), psicopedagógico (IPP), ponto de virada (IPV) e adequação de nível (IAN).

Considerei em risco o aluno com IAN abaixo de 7, ou seja, que está atrás da fase ideal para a idade dele. Uma coisa boa que apareceu logo de cara: a proporção de alunos em risco caiu de 69,9% em 2022 para 54,4% em 2023 e 46,2% em 2024.

## O que tem aqui

- `etl_process.py`: junta as três abas da planilha, padroniza as colunas e cria a variável alvo e duas features novas: `delta_IDA` (quanto o desempenho mudou em relação ao ano anterior) e `is_new` (se é o primeiro ano do aluno na base). Gera o `base_unificada.csv`.
- `model_xgboost.py`: treina o modelo e salva o `.pkl`, as métricas, a curva de aprendizado e o gráfico do SHAP.
- `exploratory_analysis.py`: os gráficos que aparecem no painel.
- `main.py`: o app em Streamlit, com três abas: análise de impacto, simulador de risco e detalhes técnicos.

## Modelo

Usei XGBoost, treinando com 2022 e 2023 e testando com 2024, para simular o uso real: o modelo prevê o risco de alunos de um ano que ele nunca viu. Como as classes são desbalanceadas, ajustei o peso delas e baixei o limiar de decisão para 0,3.

Resultado no teste (alunos de 2024):

| Métrica | Valor |
|---|---|
| Recall | 99,8% |
| Precisão | 51,1% |
| F1 | 0,68 |
| AUC-ROC | 0,58 |
| Acurácia | 51,5% |

Priorizei o recall de propósito. Num programa preventivo, deixar de acompanhar um aluno que precisava é bem pior do que acompanhar alguém que não precisava. O custo disso é que metade dos alertas são falsos. E a AUC de 0,58 mostra que, com essas variáveis, o modelo ainda separa pouco os dois grupos. É o ponto que eu mais quero melhorar.

Esses são os números da versão entregue, salvos no `metrics.pkl`. Para reproduzir exatamente esse resultado, o XGBoost está fixado na versão 3.1.3 no `requirements.txt`: nas versões mais novas, o treino para em outra iteração e o recall muda um pouco.

O `shap_summary.png` mostra quais indicadores pesam mais em cada previsão.

## Próximos passos

- Hoje o early stopping do XGBoost usa 2024 para validar, que é o mesmo ano do teste. O certo é separar um pedaço de 2023 para isso e deixar 2024 só para o teste final.
- Testar novas variáveis, como a evolução de cada indicador entre os anos, para melhorar a precisão.

## Como rodar

```
pip install -r requirements.txt
streamlit run main.py
```

Para refazer a base e treinar o modelo de novo:

```
pip install shap scipy openpyxl
python etl_process.py
python model_xgboost.py
```

Tecnologias: Python, Pandas, XGBoost, Scikit-learn, SHAP, Plotly e Streamlit.

Bianca Neves · [LinkedIn](https://www.linkedin.com/in/bianca-lima-neves/)
