"""Testes de desempenho do modelo: um modelo abaixo destes limites não deve ir para produção.

Os testes usam o conjunto de teste do holdout (api/model/dados_teste.csv),
exportado pelo notebook e nunca visto pelo modelo durante o treino.
"""

import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, recall_score

from classificador import DIRETORIO_MODELO, ClassificadorAluguel

FAIXAS = ["economico", "medio", "alto"]

# Limites mínimos de desempenho. O modelo atual obteve acurácia 0,727, F1 macro 0,730,
# menor recall por faixa 0,647 (medio) e 0,5% de erros graves. Os limites ficam alguns
# pontos abaixo disso: exigentes, mas sem falhar por pequenas variações de um novo treino.
ACURACIA_MINIMA = 0.70
F1_MACRO_MINIMO = 0.70
RECALL_MINIMO_POR_FAIXA = 0.60
ERROS_GRAVES_MAXIMO = 0.02  # imóvel econômico previsto como alto, ou o contrário


@pytest.fixture(scope="module")
def classificador():
    return ClassificadorAluguel()


@pytest.fixture(scope="module")
def dados_teste():
    return pd.read_csv(DIRETORIO_MODELO / "dados_teste.csv")


@pytest.fixture(scope="module")
def previsoes(classificador, dados_teste):
    return classificador.prever_lote(dados_teste)


def test_acuracia_minima(dados_teste, previsoes):
    acuracia = accuracy_score(dados_teste["faixa"], previsoes)
    assert acuracia >= ACURACIA_MINIMA, f"Acurácia {acuracia:.3f} abaixo de {ACURACIA_MINIMA}"


def test_f1_macro_minimo(dados_teste, previsoes):
    f1 = f1_score(dados_teste["faixa"], previsoes, average="macro")
    assert f1 >= F1_MACRO_MINIMO, f"F1 macro {f1:.3f} abaixo de {F1_MACRO_MINIMO}"


@pytest.mark.parametrize("faixa", FAIXAS)
def test_recall_minimo_por_faixa(dados_teste, previsoes, faixa):
    recalls = recall_score(dados_teste["faixa"], previsoes, labels=FAIXAS, average=None)
    recall = dict(zip(FAIXAS, recalls))[faixa]
    assert recall >= RECALL_MINIMO_POR_FAIXA, (
        f"Recall da faixa '{faixa}' {recall:.3f} abaixo de {RECALL_MINIMO_POR_FAIXA}"
    )


def test_erros_graves_raros(dados_teste, previsoes):
    reais = dados_teste["faixa"]
    graves = ((reais == "economico") & (previsoes == "alto")) | (
        (reais == "alto") & (previsoes == "economico")
    )
    taxa = graves.mean()
    assert taxa <= ERROS_GRAVES_MAXIMO, f"Erros graves {taxa:.1%} acima de {ERROS_GRAVES_MAXIMO:.0%}"


def test_probabilidades_validas(classificador, dados_teste):
    probabilidades = classificador.pipeline.predict_proba(dados_teste[classificador.atributos])
    assert set(classificador.pipeline.classes_) == set(FAIXAS)
    assert ((probabilidades >= 0) & (probabilidades <= 1)).all()
    assert probabilidades.sum(axis=1) == pytest.approx(1.0)
