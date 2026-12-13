# Vídeo de demonstração

> Link do vídeo: _a adicionar_

## Roteiro (até 3 minutos)

O foco do vídeo é a aplicação rodando e chamando o modelo, então ela ocupa a maior parte do tempo.

| Tempo | O que mostrar | O que falar |
| --- | --- | --- |
| 0:00 a 0:15 | README no GitHub | "O PrediCasa diz em que faixa de aluguel um imóvel se encaixa: econômico, médio ou alto. O modelo foi treinado com 10 mil anúncios reais de cinco cidades." |
| 0:15 a 0:55 | Notebook no Colab: tabela dos 12 pipelines, tabela de comparação e critérios no teste | "Comparei KNN, Árvore, Naive Bayes e SVM com dados originais, padronizados e normalizados, otimizei os hiperparâmetros e o SVM venceu, com 73% de acerto em imóveis que ele nunca viu. O modelo é exportado em um arquivo .pkl." |
| 0:55 a 1:10 | `api/ml/carregador.py` no editor | "O back-end em Flask carrega esse arquivo uma vez, quando a aplicação sobe." |
| 1:10 a 2:20 | Aplicação no navegador: os 3 imóveis abaixo e depois área -10 | "Uma kitnet em Campinas sai como econômico. Um apartamento de 70 m² em São Paulo sai como médio. Uma cobertura sai como alto. A tela mostra também a probabilidade de cada faixa. Se eu digitar um valor inválido, a aplicação avisa qual campo corrigir." |
| 2:20 a 2:45 | Terminal rodando `pytest` | "Os testes medem o modelo em imóveis separados só para isso. Se alguém trocar o modelo por um pior, eles falham e o modelo não vai para a aplicação." |
| 2:45 a 3:00 | De volta ao README | "O código, o notebook e os testes estão neste repositório. Obrigado!" |

## Imóveis para a demonstração

| Imóvel | Cidade | Área | Quartos | Banheiros | Vagas | Andar | Condomínio | IPTU | Faixa esperada |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kitnet | Campinas | 30 | 1 | 1 | 0 | 1 | 150 | 20 | Econômico |
| Apartamento | São Paulo | 70 | 2 | 2 | 1 | 8 | 900 | 150 | Médio |
| Cobertura | São Paulo | 300 | 4 | 5 | 4 | 8 | 3500 | 1200 | Alto |

## Dicas de gravação

- Deixe a aplicação aberta e o notebook já executado antes de começar a gravar.
- Aumente o zoom do navegador e do terminal para o texto ficar legível.
- Grave em uma tomada só e corte as pausas depois, se precisar.
