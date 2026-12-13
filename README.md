# PrediCasa

**Em que faixa de aluguel um imóvel se encaixa?** Você informa cidade, área, quartos, condomínio e outros dados do anúncio, e o PrediCasa responde se o aluguel esperado é **econômico**, **médio** ou **alto**. Por trás, um modelo de *machine learning* treinado com mais de 10 mil anúncios reais de cinco cidades brasileiras.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/henriquexaud/predicasa/blob/main/notebook/predicasa.ipynb)
[![CI](https://github.com/henriquexaud/predicasa/actions/workflows/ci.yml/badge.svg)](https://github.com/henriquexaud/predicasa/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E)
![Flask](https://img.shields.io/badge/Flask-3.1-000000)

![Tela do PrediCasa](docs/tela.png)

MVP da pós-graduação em Engenharia de Software (PUC-Rio).

> **Vídeo de demonstração (até 3 min):** veja [docs/video.md](docs/video.md).

## Onde está cada parte da entrega

| Requisito do MVP | Onde está |
| --- | --- |
| Notebook no Colab, com dataset lido por URL | [`notebook/predicasa.ipynb`](notebook/predicasa.ipynb) (botão **Abrir no Colab** acima) |
| Holdout, normalização e padronização, KNN, Árvore, Naive Bayes e SVM, otimização, comparação e exportação | Seções 6 a 13 do notebook |
| Análise dos resultados e conclusão | Seções 15 e 16 do notebook |
| Reflexão sobre segurança e anonimização | Seção 14 do notebook e [Segurança](#segurança) abaixo |
| Back-end que carrega o modelo | [`api/app.py`](api/app.py) e [`api/ml/`](api/ml) |
| Front-end para digitar um imóvel e ver a previsão | [`api/templates/index.html`](api/templates/index.html) e [`api/static/`](api/static) |
| Teste com PyTest que barra um modelo pior | [`api/tests/test_modelo.py`](api/tests/test_modelo.py) |
| Vídeo | [`docs/video.md`](docs/video.md) |

## O problema

Quem anuncia ou procura um imóvel para alugar quer saber se o preço faz sentido para o que o imóvel oferece. O PrediCasa trata isso como um problema de **classificação** em três faixas:

| Faixa | Aluguel mensal |
| --- | --- |
| Econômico | até R$ 1.900 |
| Médio | de R$ 1.900 a R$ 4.000 |
| Alto | acima de R$ 4.000 |

Cada faixa tem cerca de um terço dos imóveis.

**O que o modelo recebe:** cidade, área, quartos, banheiros, vagas, andar, se aceita pet, se é mobiliado, condomínio e IPTU.

**Dataset:** *Brazilian Houses to Rent* (2020), com anúncios de São Paulo, Rio de Janeiro, Belo Horizonte, Porto Alegre e Campinas. Fontes: [Kaggle](https://www.kaggle.com/datasets/rubenssjr/brasilian-houses-to-rent) e [OpenML](https://www.openml.org/d/42688). Uma cópia está em [`data/houses_to_rent.csv`](data/houses_to_rent.csv), e o notebook a lê pela URL *raw* do GitHub.

**História de usuário:** como pessoa que procura ou anuncia um imóvel, quero informar as características dele e ver a faixa de aluguel esperada, para saber se o preço pedido está coerente com o mercado.

**Critérios de aceitação do modelo**, medidos em imóveis que ele nunca viu:

- acerta a faixa de pelo menos **70%** dos imóveis (acurácia) e tem F1 macro de pelo menos **70%**;
- reconhece pelo menos **55%** dos imóveis de cada faixa (*recall*);
- confunde econômico com alto, ou o contrário, em no máximo **2%** dos imóveis.

<details>
<summary>Visão do projeto pelas 5 perspectivas do PerSpecML (Aula 1)</summary>

| Perspectiva | No PrediCasa |
| --- | --- |
| Objetivos | Ajudar a avaliar se o aluguel é coerente com o mercado. Sucesso = critérios de aceitação acima. |
| Experiência do usuário | Um formulário com exemplo pronto; resultado com faixa, intervalo em R$ e probabilidade de cada faixa. |
| Infraestrutura | Modelo embarcado no back-end Flask, carregado uma vez; sem banco de dados; testes no GitHub Actions. |
| Modelo | Classificação em 3 faixas; KNN, Árvore, Naive Bayes e SVM comparados; métrica principal acurácia. |
| Dados | Anúncios de 2020 em 5 cidades, sem dados pessoais; seguro incêndio e total descartados porque são calculados a partir do aluguel. |

</details>

## Como o modelo foi construído

O notebook conta a história completa, do dado bruto ao modelo exportado:

1. **Separação dos dados.** 10% dos imóveis ficam guardados como *golden dataset*, só para os testes automáticos. O resto é dividido em treino (80%) e teste (20%).
2. **Linha base.** Os 4 algoritmos são treinados com os dados originais, padronizados e normalizados (12 combinações) e comparados por validação cruzada de 10 partes.
3. **Otimização.** Para cada algoritmo, o `GridSearchCV` procura os melhores hiperparâmetros.
4. **Avaliação.** O melhor modelo é medido uma única vez no conjunto de teste.
5. **Modelo final.** Ele é treinado de novo com treino + teste, conferido no *golden dataset* e exportado com `pickle`.

| Algoritmo | Acurácia antes da otimização | Acurácia depois |
| --- | --- | --- |
| **SVM** (dados padronizados) | 0,727 | **0,728** |
| KNN (dados padronizados) | 0,695 | 0,717 |
| Árvore de decisão | 0,655 | 0,711 |
| Naive Bayes | 0,666 | 0,667 |

O **SVM** venceu. Nos imóveis que ele nunca viu:

| Critério | Exigido | Conjunto de teste | *Golden dataset* |
| --- | --- | --- | --- |
| Acurácia | ≥ 70% | 73,5% | 71,8% |
| F1 macro | ≥ 70% | 73,3% | 71,9% |
| Pior *recall* (faixa média) | ≥ 55% | 58,4% | 59,2% |
| Erros graves (econômico ↔ alto) | ≤ 2% | 0,8% | 0,6% |

A acurácia no treino (73,3%) é quase igual à do teste (73,5%), então o modelo não decorou os dados (*overfitting*). Quase todos os erros são entre faixas vizinhas, principalmente na faixa média.

## Como rodar

Requisito: Python 3.11 ou superior.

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

**Testes**

```bash
pytest
```

**Notebook:** clique em **Abrir no Colab** e use *Ambiente de execução > Executar tudo*. Não precisa de nenhuma configuração; leva cerca de 3 a 4 minutos.

## Como a aplicação funciona

```text
Navegador (HTML + CSS + JS)  ── POST /api/predict ──▶  Flask (api/app.py)
                                                          │ confere os dados (api/validacao.py)
                                                          ▼
                                             ClassificadorAluguel (api/ml/)
                                                          │ modelo carregado uma vez, na inicialização
                                                          ▼
                                             api/artefatos/modelo_aluguel.pkl
```

O arquivo `.pkl` guarda o **pipeline inteiro** (tratamento dos dados + SVM). Por isso o back-end recebe os dados do formulário do jeito que chegam, sem repetir nenhum tratamento do notebook.

Cada classe tem uma única responsabilidade:

| Arquivo | Responsabilidade |
| --- | --- |
| `api/app.py` | Rotas HTTP |
| `api/validacao.py` | Conferir tipos e limites dos dados recebidos |
| `api/ml/carregador.py` | `Carregador`: ler modelo, metadados e *golden dataset* do disco |
| `api/ml/classificador.py` | `ClassificadorAluguel`: prever a faixa e as probabilidades |
| `api/ml/avaliador.py` | `Avaliador`: calcular as métricas dos critérios de aceitação |

| Rota | Método | O que faz |
| --- | --- | --- |
| `/` | GET | Página com o formulário |
| `/api/predict` | POST | Recebe o imóvel em JSON e devolve a faixa, o intervalo em R$ e as probabilidades |
| `/api/health` | GET | Mostra o algoritmo em uso e as métricas do modelo |

Exemplo:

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

O teste do modelo funciona como uma **trava de qualidade**: se alguém trocar o arquivo do modelo por um pior, o `pytest` falha e esse modelo não deve ir para a aplicação. Os testes também rodam sozinhos no GitHub Actions a cada envio de código.

O teste usa o ***golden dataset*** ([`api/artefatos/golden_dataset.csv`](api/artefatos/golden_dataset.csv)): 1.032 imóveis separados no início do notebook, que nunca foram usados para treinar.

| Critério | Limite | Modelo atual |
| --- | --- | --- |
| Acurácia | ≥ 0,70 | 0,718 |
| F1 macro | ≥ 0,70 | 0,720 |
| *Recall* de cada faixa | ≥ 0,55 | 0,592 (pior: faixa média) |
| Erros graves (econômico ↔ alto) | ≤ 2% | 0,6% |

Os limites ficam escritos no próprio teste, para que um modelo novo não possa baixar a própria exigência. Para conferir que a trava funciona, trocamos o modelo por um Naive Bayes: 3 testes falharam.

| Arquivo | O que testa |
| --- | --- |
| [`api/tests/test_modelo.py`](api/tests/test_modelo.py) | Critérios de aceitação no *golden dataset* |
| [`api/tests/test_api.py`](api/tests/test_api.py) | Rotas e recusa de dados inválidos (erro 400) |
| [`api/tests/test_avaliador.py`](api/tests/test_avaliador.py) | Cálculo das métricas |
| [`api/tests/test_carregador.py`](api/tests/test_carregador.py) | Leitura do modelo e dos dados |

## Segurança

- Todos os campos recebidos pela API são conferidos (tipo e limites), e o tamanho da requisição é limitado.
- Nada do que o usuário digita é gravado em disco ou em log.
- O modo *debug* do Flask vem desligado.
- O `.pkl` só é carregado de dentro do repositório, porque abrir um *pickle* de origem desconhecida pode executar código malicioso.
- As versões das bibliotecas estão fixadas em `api/requirements.txt`.
- O notebook mostra como a **anonimização** se aplicaria ao problema (LGPD): com os valores exatos, 91% dos imóveis são únicos na base e poderiam ser reidentificados; agrupando área, andar e condomínio em faixas, só 6% continuam em grupos com menos de 5 imóveis iguais.

## Limitações

- Os dados são de 2020 e de 5 cidades: os valores estão defasados e o modelo não serve para outras cidades sem novo treino.
- Faltam informações que pesam no preço, como bairro e estado do imóvel.
- As faixas são as mesmas para todas as cidades: um imóvel "médio" em Campinas pode ser "alto" para o padrão local.

## Estrutura do repositório

```text
predicasa/
├── data/houses_to_rent.csv          # dataset (lido pelo notebook via URL raw)
├── notebook/predicasa.ipynb         # construção do modelo (Colab)
├── api/                             # aplicação full stack
│   ├── app.py                       # rotas Flask
│   ├── validacao.py                 # validação da entrada
│   ├── ml/                          # Carregador, ClassificadorAluguel e Avaliador
│   ├── artefatos/                   # modelo .pkl, metadados e golden dataset
│   ├── templates/ e static/         # front-end (HTML, CSS e JS)
│   ├── tests/                       # testes PyTest
│   └── requirements.txt
├── docs/                            # print da tela e roteiro do vídeo
├── .github/workflows/ci.yml         # roda flake8 e pytest a cada push
├── pytest.ini
└── setup.cfg                        # configuração do flake8
```

## Trocando o modelo

1. Rode o notebook e baixe os arquivos da pasta `modelo_exportado`.
2. Copie-os para `api/artefatos/`.
3. Confira se as versões do scikit-learn e do pandas em `metadata.json` batem com `api/requirements.txt`.
4. Rode `pytest`. Só use o modelo novo se todos os testes passarem.

## Tecnologias

Python, pandas, scikit-learn, Matplotlib, seaborn, Flask, HTML, CSS, JavaScript, PyTest, flake8 e GitHub Actions.

---

Feito por **Henrique Xaud**.
