"""Teste de desempenho do modelo.

Usa o conjunto de teste exportado pelo notebook (api/artefatos/dados_teste.csv),
que o modelo não viu no treino. Se o modelo não atender aos critérios abaixo,
ele não deve ir para a aplicação.
"""

import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, recall_score

from modelo import PASTA_ARTEFATOS, ModeloAluguel

FAIXAS = ["economico", "medio", "alto"]

# Critérios definidos na seção 1 do notebook
ACURACIA_MINIMA = 0.70
F1_MACRO_MINIMO = 0.70
RECALL_MINIMO = 0.55
ERROS_GRAVES_MAXIMO = 0.02  # imóvel econômico previsto como alto, ou o contrário


@pytest.fixture(scope="module")
def dados_teste():
    return pd.read_csv(PASTA_ARTEFATOS / "dados_teste.csv")


@pytest.fixture(scope="module")
def previsoes(dados_teste):
    return ModeloAluguel().prever_varios(dados_teste)


def test_acuracia(dados_teste, previsoes):
    acuracia = accuracy_score(dados_teste["faixa"], previsoes)
    assert acuracia >= ACURACIA_MINIMA, f"Acurácia {acuracia:.3f} abaixo de {ACURACIA_MINIMA}"


def test_f1_macro(dados_teste, previsoes):
    f1 = f1_score(dados_teste["faixa"], previsoes, average="macro")
    assert f1 >= F1_MACRO_MINIMO, f"F1 macro {f1:.3f} abaixo de {F1_MACRO_MINIMO}"


@pytest.mark.parametrize("faixa", FAIXAS)
def test_recall_por_faixa(dados_teste, previsoes, faixa):
    recalls = dict(zip(FAIXAS, recall_score(
        dados_teste["faixa"], previsoes, labels=FAIXAS, average=None
    )))
    assert recalls[faixa] >= RECALL_MINIMO, (
        f"Recall da faixa {faixa} {recalls[faixa]:.3f} abaixo de {RECALL_MINIMO}"
    )


def test_erros_graves(dados_teste, previsoes):
    reais = dados_teste["faixa"]
    graves = ((reais == "economico") & (previsoes == "alto")) | (
        (reais == "alto") & (previsoes == "economico")
    )
    assert graves.mean() <= ERROS_GRAVES_MAXIMO, (
        f"Erros graves {graves.mean():.1%} acima de {ERROS_GRAVES_MAXIMO:.0%}"
    )
