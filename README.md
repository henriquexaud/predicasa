# PrediCasa

Classificador da faixa de aluguel de um imóvel (econômico, médio ou alto) a partir de dados simples de um anúncio: cidade, área, quartos, condomínio etc.

MVP da pós em Engenharia de Software da PUC-Rio. O projeto tem duas partes: um notebook no Colab, onde o modelo é treinado, e uma aplicação web em Flask, que carrega o modelo e faz a previsão.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/henriquexaud/predicasa/blob/main/notebook/predicasa.ipynb)

![Tela do PrediCasa](docs/tela.png)

Vídeo de demonstração: _link a adicionar_

## Onde está cada parte

| Parte | Onde |
| --- | --- |
| Notebook (treino, avaliação e exportação do modelo) | [`notebook/predicasa.ipynb`](notebook/predicasa.ipynb) |
| Back-end Flask | [`api/app.py`](api/app.py) e [`api/ml/`](api/ml) |
| Front-end | [`api/templates/`](api/templates) e [`api/static/`](api/static) |
| Teste de desempenho do modelo | [`api/tests/test_modelo.py`](api/tests/test_modelo.py) |
| Modelo exportado | [`api/artefatos/`](api/artefatos) |

## O problema

A ideia é ajudar quem procura ou anuncia um imóvel a ver se o aluguel está coerente com o que o imóvel oferece. Tratei isso como classificação em três faixas, cada uma com cerca de um terço dos imóveis:

| Faixa | Aluguel |
| --- | --- |
| Econômico | até R$ 1.900 |
| Médio | de R$ 1.900 a R$ 4.000 |
| Alto | acima de R$ 4.000 |

O dataset é o *Brazilian Houses to Rent* ([Kaggle](https://www.kaggle.com/datasets/rubenssjr/brasilian-houses-to-rent)), com cerca de 10 mil anúncios de 2020 em São Paulo, Rio, BH, Porto Alegre e Campinas. Deixei uma cópia em [`data/houses_to_rent.csv`](data/houses_to_rent.csv) para o notebook ler direto pela URL raw.

Antes de treinar, defini o que seria um modelo aceitável, medido em imóveis que ele nunca viu:

- acurácia e F1 macro de pelo menos 70%;
- recall de pelo menos 55% em cada faixa;
- no máximo 2% de erros graves (econômico previsto como alto, ou o contrário).

## Resultados

Comparei KNN, Árvore de Decisão, Naive Bayes e SVM, cada um com os dados originais, normalizados e padronizados, usando validação cruzada. Depois otimizei os hiperparâmetros com `GridSearchCV`.

| Algoritmo | Acurácia (validação cruzada) |
| --- | --- |
| **SVM** | **0,728** |
| KNN | 0,717 |
| Árvore de Decisão | 0,711 |
| Naive Bayes | 0,667 |

O SVM com dados padronizados ficou com o melhor resultado. No conjunto de teste ele acertou **73,5%** das faixas, e no golden dataset (uma parte dos dados que separei só para os testes) acertou **71,8%**. Todos os critérios acima foram atendidos. A maior dificuldade é a faixa média, que fica entre as outras duas.

O passo a passo completo, com as explicações, está no notebook.

## Como rodar

Precisa de Python 3.11 ou mais novo.

```bash
git clone https://github.com/henriquexaud/predicasa.git
cd predicasa
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r api/requirements.txt

python api/app.py                # abre em http://127.0.0.1:5000
pytest                           # roda os testes
```

O notebook roda direto no Colab pelo botão lá em cima (*Ambiente de execução > Executar tudo*). Leva uns 3 a 4 minutos.

## Como a aplicação funciona

O navegador envia os dados do formulário para `POST /api/predict`. O Flask valida os campos e passa para o modelo, que devolve a faixa e a probabilidade de cada uma.

O arquivo `.pkl` guarda o pipeline inteiro (tratamento dos dados + SVM). Por isso o back-end não precisa repetir nenhum tratamento feito no notebook.

Organização do back-end:

- `app.py`: rotas;
- `validacao.py`: confere os dados recebidos;
- `ml/carregador.py`: lê o modelo e os arquivos auxiliares;
- `ml/classificador.py`: faz a previsão;
- `ml/avaliador.py`: calcula as métricas usadas no teste.

Exemplo de chamada:

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"cidade": "Rio de Janeiro", "area": 90, "quartos": 3, "banheiros": 2, "vagas": 1,
       "andar": 4, "pet": 1, "mobiliado": 0, "condominio": 1100, "iptu": 200}'
```

## Testes

O teste em `api/tests/test_modelo.py` carrega o modelo e mede o desempenho no golden dataset (1.032 imóveis que não foram usados no treino). Se alguém trocar o `.pkl` por um modelo que não atenda aos critérios, o teste falha. Testei isso trocando por um Naive Bayes, e 3 testes falharam.

Os outros testes cobrem a API (rotas e dados inválidos), a leitura dos arquivos e o cálculo das métricas. Os testes e o flake8 também rodam no GitHub Actions a cada push.

## Segurança

- A API valida tipo e faixa de todos os campos e não grava nada do que o usuário digita.
- O `.pkl` só é carregado de dentro do repositório, já que abrir um pickle de origem desconhecida pode executar código.
- As versões das bibliotecas estão fixadas no `requirements.txt`.
- No notebook tem uma seção sobre anonimização: com os valores exatos, 91% dos imóveis são únicos na base; agrupando área, andar e condomínio em faixas, esse número cai para 6%.

## Limitações

- Os dados são de 2020 e de só 5 cidades.
- Faltam informações que pesam muito no preço, como bairro e estado do imóvel.
- As faixas são as mesmas para todas as cidades.

## Trocando o modelo

1. Rode o notebook e baixe os arquivos da pasta `modelo_exportado`.
2. Copie para `api/artefatos/`.
3. Rode `pytest`. Só use o modelo novo se tudo passar.
