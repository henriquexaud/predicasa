# PrediCasa

Classificador da faixa de aluguel de um imóvel (econômico, médio ou alto) a partir de dados simples de um anúncio: cidade, área, quartos, condomínio etc.

MVP da pós em Engenharia de Software da PUC-Rio. Este repositório tem o notebook no Colab, onde o modelo é treinado, e a API em Flask, que carrega o modelo e faz a previsão. A tela fica em outro repositório: [predicasa-front](https://github.com/henriquexaud/predicasa-front).

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/henriquexaud/predicasa/blob/main/notebook/predicasa.ipynb)

![Tela do PrediCasa](docs/tela.png)

Vídeo de demonstração: _link a adicionar_

## Onde está cada parte

| Parte | Onde |
| --- | --- |
| Notebook (treino, avaliação e exportação do modelo) | [`notebook/predicasa.ipynb`](notebook/predicasa.ipynb) |
| Back-end Flask | [`api/app.py`](api/app.py) e [`api/modelo.py`](api/modelo.py) |
| Front-end (HTML, CSS e JS) | repositório [predicasa-front](https://github.com/henriquexaud/predicasa-front) |
| Teste de desempenho do modelo | [`api/tests/test_modelo.py`](api/tests/test_modelo.py) |
| Outros testes (API, validação, segurança) | [`api/tests/`](api/tests) |
| Modelo exportado | [`api/artefatos/modelo_aluguel.pkl`](api/artefatos) |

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
| **SVM** | **0,735** |
| KNN | 0,726 |
| Árvore de Decisão | 0,714 |
| Naive Bayes | 0,669 |

O SVM com dados padronizados ficou com o melhor resultado. No conjunto de teste, que o modelo não viu no treino, ele acertou **72,7%** das faixas e atendeu a todos os critérios acima. A maior dificuldade é a faixa média, que fica entre as outras duas.

O passo a passo completo, com as explicações, está no notebook.

## Como rodar

Precisa de Python 3.11 ou mais novo.

```bash
git clone https://github.com/henriquexaud/predicasa.git
cd predicasa
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r api/requirements.txt

python api/app.py                # API em http://127.0.0.1:5000
pytest                           # roda os testes
```

Para usar a tela, suba também o front-end, seguindo o README do [predicasa-front](https://github.com/henriquexaud/predicasa-front).

O notebook roda direto no Colab pelo botão lá em cima (*Ambiente de execução > Executar tudo*). Leva uns 3 a 4 minutos.

## Como a aplicação funciona

O front-end envia os dados do formulário para `POST /api/predict`. O Flask confere os campos e passa para o modelo, que devolve a faixa prevista e o intervalo de aluguel dela.

Como o front roda em outro endereço (`http://127.0.0.1:8000`), a API libera só ele por CORS. A lista de endereços permitidos fica em `ORIGENS_PERMITIDAS`, no `app.py`.

O arquivo `.pkl` guarda o pipeline inteiro (tratamento dos dados + SVM). Por isso o back-end não precisa repetir nenhum tratamento feito no notebook.

Arquivos do back-end:

- `app.py`: rotas;
- `validacao.py`: confere os dados recebidos;
- `modelo.py`: carrega o `.pkl` e faz a previsão.

Exemplo de chamada:

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"cidade": "Rio de Janeiro", "area": 90, "quartos": 3, "banheiros": 2, "vagas": 1,
       "andar": 4, "pet": 1, "mobiliado": 0, "condominio": 1100, "iptu": 200}'
```

## Testes

O teste em `api/tests/test_modelo.py` carrega o modelo e mede o desempenho no conjunto de teste exportado pelo notebook (2.063 imóveis que não foram usados no treino). Se alguém trocar o `.pkl` por um modelo que não atenda aos critérios, o teste falha. Testei isso trocando por um Naive Bayes, e o teste falhou.

No mesmo arquivo, o teste treina KNN, Árvore de Decisão e Naive Bayes com os mesmos dados e passa os três pela mesma régua do SVM (a mesma função `reprovacoes`, com os quatro critérios). Os três falham de propósito (FAILED), mostrando que a régua barra modelos mais fracos e só o SVM passa. Para ver só o resultado e a acurácia de cada modelo: `pytest api/tests/test_modelo.py -v -s --tb=no -rN --no-header` (SVM 72,7% passa; KNN 66,8%, Árvore 66,7% e Naive Bayes 68,0% falham). Esses três têm a marca `demonstracao`, e o GitHub Actions roda `pytest -m "not demonstracao"` para o CI não ficar vermelho por uma falha proposital.

Os outros testes usam o que vi na disciplina de Teste e Qualidade de Software:

- `test_validacao.py` (testes de unidade): montei os casos com análise do valor limite e classes de equivalência. Para cada campo com faixa de valores, testo o mínimo e o máximo (devem passar) e os valores logo fora, mínimo - 1 e máximo + 1 (devem ser recusados). Também tem um caso para cada tipo de entrada inválida: texto, número decimal, campo vazio, cidade fora da lista e campo ausente.
- `test_api.py` (testes de integração): chamam as rotas como o navegador faria.
- `test_seguranca.py`: confere as proteções da seção abaixo.

São 65 testes (62 passam e 3 falham de propósito, os dos modelos mais fracos), e a maioria é de unidade, que é rápida, como sugere a pirâmide de testes.

No GitHub Actions, a cada push, rodam o flake8 (estilo), o `bandit` (análise estática de segurança), o `pip-audit` (procura vulnerabilidades conhecidas nas versões das bibliotecas) e o PyTest.

## Segurança

Pensei nas ameaças a partir das entradas da aplicação (o formulário e o arquivo do modelo), como na modelagem de ameaças vista em Desenvolvimento de Software Seguro:

- Dados maliciosos ou absurdos no formulário: a API valida tipo e faixa de todos os campos e recusa requisições com mais de 16 KB. Nada do que o usuário digita é gravado.
- Arquivo do modelo trocado ou corrompido: abrir um pickle alterado pode executar código. O notebook salva o hash SHA-256 do `.pkl` no `metadata.json`, e o back-end confere esse hash antes de abrir o arquivo. Se não bater, a aplicação não sobe. Isso garante a integridade do arquivo; para garantir também quem gerou o modelo, seria preciso uma assinatura digital.
- Resposta aberta dentro de outro site (clickjacking) ou carregando scripts de fora: as respostas têm cabeçalhos de segurança (`Content-Security-Policy`, `X-Content-Type-Options` e `Referrer-Policy`).
- Outro site chamando a API pelo navegador: o CORS só libera os endereços do front-end, em vez de liberar qualquer site com `*`.
- Biblioteca com falha conhecida: as versões estão fixadas no `requirements.txt` e o `pip-audit` confere todas a cada push. O `bandit` apontou o uso do `pickle` (CWE-502); depois de colocar a verificação do hash, marquei essa linha com `# nosec`.
- No notebook tem uma seção sobre anonimização: com os valores exatos, 91% dos imóveis são únicos na base; agrupando área, andar e condomínio em faixas, esse número cai para 6%.

## Limitações

- Os dados são de 2020 e de só 5 cidades.
- Faltam informações que pesam muito no preço, como bairro e estado do imóvel.
- As faixas são as mesmas para todas as cidades.

## Trocando o modelo

1. Rode o notebook e baixe os três arquivos da pasta `modelo_exportado`.
2. Copie todos para `api/artefatos/` (o `metadata.json` novo traz o hash do `.pkl` novo).
3. Rode `pytest`. Só use o modelo novo se tudo passar.
