# PrediCasa

**Em que faixa de aluguel um imóvel se encaixa?** O PrediCasa responde com um modelo de *machine learning* treinado em mais de 10 mil anúncios reais de São Paulo, Rio de Janeiro, Belo Horizonte, Porto Alegre e Campinas.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/henriquexaud/predicasa/blob/main/notebook/predicasa.ipynb)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E)
![Flask](https://img.shields.io/badge/Flask-3.1-000000)
![Testes](https://img.shields.io/badge/PyTest-26%20testes-0A9EDC)
[![CI](https://github.com/henriquexaud/predicasa/actions/workflows/ci.yml/badge.svg)](https://github.com/henriquexaud/predicasa/actions/workflows/ci.yml)

![Tela do PrediCasa](docs/tela.png)

MVP da pós-graduação em Engenharia de Software: uma aplicação full stack integrada a um modelo de classificação treinado com Python e scikit-learn.

> **Vídeo de demonstração:** veja [docs/video.md](docs/video.md).

---

## O problema

Quem anuncia ou procura um imóvel para alugar quer saber se o preço é coerente com o que o imóvel oferece. O PrediCasa trata isso como **classificação**: a partir de dados que aparecem em qualquer anúncio, o modelo prevê a faixa de aluguel.

| Faixa | Aluguel mensal |
| --- | --- |
| Econômico | até R$ 1.900 |
| Médio | acima de R$ 1.900 até R$ 4.000 |
| Alto | acima de R$ 4.000 |

As faixas são os **tercis** do aluguel, ou seja, cada uma tem cerca de um terço dos imóveis.

**Entradas do modelo:** cidade, área, quartos, banheiros, vagas, andar, aceita pet, mobiliado, condomínio e IPTU.

**Dataset:** *Brazilian Houses to Rent* (2020), disponível no [Kaggle](https://www.kaggle.com/datasets/rubenssjr/brasilian-houses-to-rent) e no [OpenML](https://www.openml.org/d/42688). Uma cópia está em [`data/houses_to_rent.csv`](data/houses_to_rent.csv), e o notebook a lê pela URL *raw* do GitHub.

## Especificação

**História de usuário**

> **Como** pessoa que procura ou anuncia um imóvel para alugar,
> **quero** informar as características do imóvel e ver em que faixa de aluguel ele se encaixa,
> **para** saber se o preço pedido está coerente com o mercado.

**Critérios de aceitação** (BDD)

| # | Dado que | Quando | Então |
| --- | --- | --- | --- |
| 1 | o modelo é avaliado em imóveis que não viu no treino | ele classifica esses imóveis | acerta a faixa de pelo menos **70%** (acurácia) e tem **F1 macro ≥ 70%** |
| 2 | cada faixa importa para o usuário | ele classifica imóveis de uma faixa | reconhece pelo menos **55%** deles (*recall* de cada faixa) |
| 3 | confundir econômico com alto engana muito o usuário | ele erra | esse **erro grave** acontece em no máximo **2%** dos imóveis |
| 4 | o usuário preencheu o formulário | pede a classificação | vê a faixa, o intervalo em R$ e a probabilidade de cada faixa; com valor inválido, vê qual campo corrigir |

Os critérios 1 a 3 são verificados pelo notebook e de novo pelo PyTest, no *golden dataset*. O critério 4 é coberto pelos testes da API.

<details>
<summary><b>Visão geral pelas 5 perspectivas do PerSpecML</b></summary>

| Perspectiva | No PrediCasa |
| --- | --- |
| **Objetivos** | Ajudar a avaliar se o aluguel de um imóvel é coerente com o mercado. Sucesso = critérios de aceitação acima. |
| **Experiência do usuário** | Formulário único com exemplo pronto; resultado com faixa, intervalo em R$ e probabilidades, para o usuário ver o quanto o modelo está seguro. |
| **Infraestrutura** | Modelo embarcado no back-end Flask, carregado uma vez na inicialização; sem banco de dados; CI no GitHub Actions. |
| **Modelo** | Classificação em 3 faixas; KNN, árvore, Naive Bayes e SVM comparados; métrica principal acurácia (classes equilibradas). |
| **Dados** | 10 mil anúncios de 2020 em 5 cidades; sem dados pessoais; seguro incêndio e total descartados por vazamento; *golden dataset* reservado para os testes. |

</details>

## Resultados

O notebook segue o roteiro da disciplina:

1. **Separação dos dados:** 10% viram o *golden dataset*, reservado para os testes automatizados. O restante é dividido em treino (80%) e teste (20%), sempre de forma estratificada.
2. **Linha base:** 4 algoritmos × 3 versões dos dados (originais, padronizados e normalizados) = **12 pipelines**, comparados por validação cruzada estratificada de 10 partições.
3. **Otimização** de hiperparâmetros com `GridSearchCV`, com a transformação dos dados também como hiperparâmetro.
4. **Avaliação** do melhor modelo no teste, uma única vez, e diagnóstico de *overfitting*.
5. **Modelo final** retreinado com treino + teste, medido no *golden dataset* e exportado com `pickle`.

| Algoritmo | Acurácia base (melhor escala) | Acurácia otimizada |
| --- | --- | --- |
| **SVM** (RBF, C=10, gamma=0,01, padronização) | 0,727 | **0,728** |
| KNN (31 vizinhos, Manhattan, padronização) | 0,695 | 0,717 |
| Árvore de decisão (profundidade 8, entropia) | 0,655 | 0,711 |
| Naive Bayes | 0,666 | 0,667 |

O **SVM** foi escolhido. Resultado em imóveis que o modelo não viu:

| Critério | Exigido | Teste (*holdout*) | *Golden dataset* (modelo final) |
| --- | --- | --- | --- |
| Acurácia | ≥ 70% | 73,5% | 71,8% |
| F1 macro | ≥ 70% | 73,3% | 71,9% |
| Pior *recall* por faixa (médio) | ≥ 55% | 58,4% | 59,2% |
| Erros graves (econômico ↔ alto) | ≤ 2% | 0,8% | 0,6% |

Acurácia no treino (73,3%), na validação cruzada (72,8%) e no teste (73,5%) são muito próximas: não há *overfitting*. A maioria dos erros acontece entre faixas vizinhas, principalmente na faixa média, que fica entre as outras duas. A análise completa está no [notebook](notebook/predicasa.ipynb).

## Como rodar

Requisitos: Python 3.11 ou superior.

```bash
git clone https://github.com/henriquexaud/predicasa.git
cd predicasa
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r api/requirements.txt
```

**Aplicação**

```bash
python api/app.py
```

Abra http://127.0.0.1:5000, clique em **Preencher exemplo** e depois em **Classificar**.

**Testes e verificação de estilo**

```bash
pytest
flake8 api tests
```

**Notebook:** clique no botão **Abrir no Colab** acima e use *Ambiente de execução > Executar tudo*. Ele roda sem nenhuma configuração.

## Arquitetura

```text
Navegador (HTML + CSS + JS)  ──POST /api/predict──▶  Flask (api/app.py)
                                                       │ valida a entrada (api/validacao.py)
                                                       ▼
                                          ClassificadorAluguel (api/ml/classificador.py)
                                                       │ artefatos lidos uma vez, pelo Carregador
                                                       ▼
                                          api/artefatos/modelo_aluguel.pkl
                                          (pipeline: one-hot + escala + SVM)
```

O código do back-end segue o **princípio da responsabilidade única** (SRP), como na disciplina: cada classe faz uma coisa só.

| Classe / módulo | Responsabilidade |
| --- | --- |
| `Carregador` (`api/ml/carregador.py`) | Ler os artefatos do disco: modelo (`pickle`), metadados e *golden dataset* |
| `ClassificadorAluguel` (`api/ml/classificador.py`) | Prever a faixa e as probabilidades de um imóvel |
| `Avaliador` (`api/ml/avaliador.py`) | Calcular as métricas dos critérios de aceitação |
| `validacao.py` | Conferir tipos e intervalos dos dados recebidos |
| `app.py` | Rotas HTTP |

O modelo é exportado como **um pipeline único** (pré-processamento + classificador). Assim o back-end recebe os dados crus do formulário e não repete nenhum tratamento feito no notebook.

| Rota | Método | Descrição |
| --- | --- | --- |
| `/` | GET | Página com o formulário |
| `/api/predict` | POST | Recebe o imóvel em JSON e devolve a faixa, o intervalo em R$ e a probabilidade de cada faixa |
| `/api/health` | GET | Algoritmo em uso e métricas do modelo |

Exemplo de chamada:

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"cidade": "Rio de Janeiro", "area": 90, "quartos": 3, "banheiros": 2, "vagas": 1,
       "andar": 4, "pet": 1, "mobiliado": 0, "condominio": 1100, "iptu": 200}'
```

```json
{
  "faixa": "medio",
  "intervalo": {"min": 1900.0, "max": 4000.0},
  "probabilidades": {"alto": 0.0487, "economico": 0.2634, "medio": 0.6879}
}
```

## Testes automatizados

Os testes funcionam como um **portão de qualidade**: se o arquivo do modelo for trocado por um pior, `pytest` falha e o modelo não deve ser implantado. Eles rodam no **GitHub Actions** a cada push, junto com o `flake8`.

[`tests/test_modelo.py`](tests/test_modelo.py) mede o modelo no ***golden dataset*** ([`api/artefatos/golden_dataset.csv`](api/artefatos/golden_dataset.csv)): 1.032 imóveis separados no início do notebook, que nunca entraram em treino, nem no retreino final.

| Critério de aceitação | Métrica | Limite | Modelo atual |
| --- | --- | --- | --- |
| Acerto geral | Acurácia | ≥ 0,70 | 0,718 |
| Equilíbrio entre faixas | F1 macro | ≥ 0,70 | 0,720 |
| Nenhuma faixa esquecida | *Recall* de cada faixa | ≥ 0,55 | 0,592 (pior faixa: médio) |
| Erros graves raros | Econômico ↔ alto | ≤ 2% | 0,6% |

Os limites ficam no próprio teste, e não nos artefatos do modelo, para que um modelo novo não possa rebaixar a própria exigência. Como verificação, trocar o modelo por um Naive Bayes faz 3 testes falharem.

| Arquivo | O que testa |
| --- | --- |
| [`tests/test_modelo.py`](tests/test_modelo.py) | Critérios de aceitação no *golden dataset* e probabilidades válidas |
| [`tests/test_avaliador.py`](tests/test_avaliador.py) | Cálculo das métricas, com modelos falsos de resultado conhecido |
| [`tests/test_carregador.py`](tests/test_carregador.py) | Carga do *golden dataset*, do modelo e dos metadados |
| [`tests/test_api.py`](tests/test_api.py) | Rotas e validação: campos ausentes, valores fora do intervalo, cidade desconhecida e corpo que não é JSON recebem erro 400 |

## Segurança e privacidade

- **Validação** de tipo e de intervalo em todos os campos recebidos pela API, com tamanho máximo de requisição.
- **Nenhum dado** digitado pelo usuário é gravado em disco ou em log.
- **Modo debug** do Flask desligado por padrão (ative com `FLASK_DEBUG=1` só em desenvolvimento).
- O arquivo **`.pkl` só é carregado de dentro do repositório**: desserializar um *pickle* de origem desconhecida pode executar código.
- **Dependências com versões fixadas** em `api/requirements.txt`.
- O notebook tem uma seção sobre **anonimização** aplicada ao problema (generalização, k-anonimato, pseudonimização e minimização, à luz da LGPD), com uma demonstração: com os valores exatos, 91% dos imóveis são únicos na base; após generalizar os quase-identificadores, só 6% ficam em grupos com menos de 5 iguais.

## Limitações

- Dados de 2020 e de apenas 5 cidades: os valores em reais estão defasados e o modelo não deve ser usado em outras cidades sem novo treino.
- Faltam informações que pesam no preço, como bairro, idade e estado do imóvel.
- As faixas são nacionais: um imóvel "médio" em Campinas pode ser "alto" para o padrão local.

## Estrutura do repositório

```text
predicasa/
├── README.md
├── pytest.ini
├── setup.cfg                      # configuração do flake8
├── .github/workflows/ci.yml       # CI: flake8 + pytest a cada push
├── data/
│   └── houses_to_rent.csv         # dataset lido pela URL raw
├── notebook/
│   └── predicasa.ipynb            # treino e avaliação do modelo (Colab)
├── api/
│   ├── app.py                     # Flask: rotas
│   ├── validacao.py               # validação da entrada
│   ├── requirements.txt
│   ├── ml/
│   │   ├── carregador.py          # Carregador: lê os artefatos
│   │   ├── classificador.py       # ClassificadorAluguel: predição
│   │   └── avaliador.py           # Avaliador: métricas dos critérios
│   ├── artefatos/
│   │   ├── modelo_aluguel.pkl     # pipeline exportado pelo notebook
│   │   ├── metadata.json          # faixas, critérios, métricas e versões
│   │   └── golden_dataset.csv     # dados reservados para os testes
│   ├── templates/index.html
│   └── static/                    # style.css e script.js
├── tests/
│   ├── test_modelo.py             # critérios de aceitação do modelo
│   ├── test_avaliador.py          # cálculo das métricas
│   ├── test_carregador.py         # carga dos artefatos
│   └── test_api.py                # rotas e validação da API
└── docs/
    ├── tela.png
    └── video.md
```

## Substituindo o modelo

1. Rode o notebook (no Colab ou localmente) e baixe os arquivos da pasta `modelo_exportado`.
2. Copie-os para `api/artefatos/`.
3. Instale as versões de scikit-learn e pandas registradas em `metadata.json` e ajuste `api/requirements.txt`.
4. Rode `pytest`. Só implante o modelo novo se todos os testes passarem.

## Tecnologias

Python, pandas, scikit-learn, Matplotlib, seaborn, Flask, HTML, CSS, JavaScript, PyTest, flake8 e GitHub Actions.

---

Feito por **Henrique Xaud** como MVP da pós-graduação em Engenharia de Software.
