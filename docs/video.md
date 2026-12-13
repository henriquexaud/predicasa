# Vídeo de demonstração

> Link do vídeo: _a adicionar_

## Roteiro (até 3 minutos)

| Tempo | O que mostrar | O que falar |
| --- | --- | --- |
| 0:00 a 0:20 | README no GitHub | O problema: em que faixa de aluguel um imóvel se encaixa, com dados reais de 5 cidades |
| 0:20 a 1:00 | Notebook no Colab, rolando pelas seções | Golden dataset e holdout, os 12 pipelines (4 algoritmos × dados originais, padronizados e normalizados), otimização, tabela de comparação e por que o SVM venceu |
| 1:00 a 1:15 | Retreino com todos os dados, exportação com pickle e pasta `api/artefatos` | O pipeline inteiro foi salvo e é ele que o back-end carrega |
| 1:15 a 2:15 | Aplicação rodando com 2 ou 3 imóveis | Um imóvel simples (econômico), um grande em São Paulo (alto), as probabilidades e uma entrada inválida com a mensagem de erro |
| 2:15 a 2:45 | Terminal rodando `pytest` | Os testes medem o modelo no golden dataset e barrariam um modelo que não atenda aos critérios de aceitação |
| 2:45 a 3:00 | De volta ao README | Fechamento: o que foi entregue e os cuidados com segurança |

## Imóveis sugeridos para a demonstração

| Imóvel | Cidade | Área | Quartos | Banheiros | Vagas | Andar | Condomínio | IPTU | Faixa esperada |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Kitnet | Campinas | 30 | 1 | 1 | 0 | 1 | 150 | 20 | Econômico |
| Apartamento | São Paulo | 70 | 2 | 2 | 1 | 8 | 900 | 150 | Médio |
| Cobertura | São Paulo | 300 | 4 | 5 | 4 | 8 | 3500 | 1200 | Alto |
