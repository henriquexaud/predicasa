# PrediCasa

**Em que faixa de aluguel um imóvel se encaixa?** O PrediCasa responde com um modelo de *machine learning* treinado em mais de 10 mil anúncios reais de São Paulo, Rio de Janeiro, Belo Horizonte, Porto Alegre e Campinas.

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/henriquexaud/predicasa/blob/main/notebook/predicasa.ipynb)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E)
![Flask](https://img.shields.io/badge/Flask-3.1-000000)
![Testes](https://img.shields.io/badge/PyTest-20%20testes-0A9EDC)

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

## Resultados

Os quatro algoritmos foram comparados com **validação cruzada** no conjunto de treino, cada um com **otimização de hiperparâmetros** (`GridSearchCV`), incluindo a escolha entre **normalização** e **padronização**.

| Algoritmo | F1 macro base (CV 10) | F1 macro otimizado (CV 5) |
| --- | --- | --- |
| **SVM** (RBF, C=10, padronização) | 0,735 | **0,735** |
| KNN (31 vizinhos, Manhattan, padronização) | 0,697 | 0,725 |
| Árvore de Decisão (profundidade 6) | 0,658 | 0,711 |
| Naive Bayes | 0,661 | 0,661 |

O **SVM** foi escolhido e avaliado uma única vez no conjunto de teste (20% dos dados, separado no início):

- **Acurácia:** 72,7%
- **F1 macro:** 0,730
- **Erros graves** (econômico previsto como alto, ou o contrário): 0,5%

A maioria dos erros acontece entre faixas vizinhas, principalmente na faixa média, que fica entre as outras duas. A análise completa está no [notebook](notebook/predicasa.ipynb).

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

**Testes**

```bash
pytest
```

**Notebook:** clique no botão **Abrir no Colab** acima e use *Ambiente de execução > Executar tudo*. Ele roda sem nenhuma configuração.

## Arquitetura

```text
Navegador (HTML + CSS + JS)  ──POST /api/predict──▶  Flask (api/app.py)
                                                       │ valida a entrada
                                                       ▼
                                          ClassificadorAluguel (api/classificador.py)
                                                       │ carrega uma vez na inicialização
                                                       ▼
                                          api/model/modelo_aluguel.pkl
                                          (pipeline: one-hot + escala + SVM)
```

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
  "probabilidades": {"alto": 0.0432, "economico": 0.2644, "medio": 0.6924}
}
```

## Testes automatizados

Os testes em [`tests/test_model.py`](tests/test_model.py) funcionam como um **portão de qualidade**: se o arquivo do modelo for trocado por um pior, `pytest` falha e o modelo não deve ser implantado. Eles usam o conjunto de teste do *holdout* ([`api/model/dados_teste.csv`](api/model/dados_teste.csv)), que o modelo nunca viu no treino.

| Requisito | Métrica | Limite | Modelo atual |
| --- | --- | --- | --- |
| Acerto geral | Acurácia | ≥ 0,70 | 0,727 |
| Equilíbrio entre faixas | F1 macro | ≥ 0,70 | 0,730 |
| Nenhuma faixa esquecida | Recall de cada faixa | ≥ 0,60 | 0,647 (pior faixa: médio) |
| Erros graves raros | Econômico ↔ alto | ≤ 2% | 0,5% |

Os limites ficam alguns pontos abaixo do resultado atual: exigentes o bastante para barrar um modelo pior, sem falhar por pequenas variações de um novo treino. Como verificação, trocar o modelo por um Naive Bayes (acurácia de cerca de 0,67) faz 3 testes falharem.

Os testes em [`tests/test_api.py`](tests/test_api.py) verificam as rotas e a validação: campos ausentes, valores fora do intervalo, cidade desconhecida e corpo que não é JSON recebem erro 400.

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
├── data/
│   └── houses_to_rent.csv         # dataset lido pela URL raw
├── notebook/
│   └── predicasa.ipynb            # treino e avaliação do modelo (Colab)
├── api/
│   ├── app.py                     # Flask: rotas e validação
│   ├── classificador.py           # carga do modelo e predição
│   ├── requirements.txt
│   ├── model/
│   │   ├── modelo_aluguel.pkl     # pipeline exportado pelo notebook
│   │   ├── metadata.json          # faixas, métricas e versões
│   │   └── dados_teste.csv        # conjunto de teste do holdout
│   ├── templates/index.html
│   └── static/                    # style.css e script.js
├── tests/
│   ├── test_model.py              # desempenho mínimo do modelo
│   └── test_api.py                # rotas e validação da API
└── docs/
    ├── tela.png
    └── video.md
```

## Substituindo o modelo

1. Rode o notebook (no Colab ou localmente) e baixe os arquivos da pasta `modelo_exportado`.
2. Copie-os para `api/model/`.
3. Instale as versões de scikit-learn e pandas registradas em `metadata.json` e ajuste `api/requirements.txt`.
4. Rode `pytest`. Só implante o modelo novo se todos os testes passarem.

## Tecnologias

Python, pandas, scikit-learn, Matplotlib, seaborn, Flask, HTML, CSS, JavaScript e PyTest.

---

Feito por **Henrique Xaud** como MVP da pós-graduação em Engenharia de Software.
