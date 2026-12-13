"""Testes de desempenho do modelo no golden dataset.

Um modelo que não atender a estes critérios não deve ir para a aplicação.
O golden dataset (api/artefatos/golden_dataset.csv) foi separado no início do
notebook e nunca foi usado em treino, nem no retreino final do modelo.

Os limites vêm dos critérios de aceitação da especificação (README e seção 1
do notebook). Eles ficam aqui, no teste, e não nos artefatos do modelo, para que
um modelo novo não possa rebaixar a própria exigência.
"""

import pytest

from ml import FAIXAS, Avaliador, Carregador, ClassificadorAluguel

ACURACIA_MINIMA = 0.70
F1_MACRO_MINIMO = 0.70
RECALL_MINIMO_POR_FAIXA = 0.55
ERROS_GRAVES_MAXIMO = 0.02  # imóvel econômico previsto como alto, ou o contrário


@pytest.fixture(scope="module")
def classificador():
    return ClassificadorAluguel.carregar()


@pytest.fixture(scope="module")
def golden_dataset():
    return Carregador().carregar_dados("golden_dataset.csv")


@pytest.fixture(scope="module")
def metricas(classificador, golden_dataset):
    X = golden_dataset[classificador.atributos]
    y = golden_dataset["faixa"]
    return Avaliador().avaliar(classificador.modelo, X, y)


def test_acuracia_minima(metricas):
    assert metricas["acuracia"] >= ACURACIA_MINIMA, (
        f"Acurácia {metricas['acuracia']:.3f} abaixo de {ACURACIA_MINIMA}"
    )


def test_f1_macro_minimo(metricas):
    assert metricas["f1_macro"] >= F1_MACRO_MINIMO, (
        f"F1 macro {metricas['f1_macro']:.3f} abaixo de {F1_MACRO_MINIMO}"
    )


@pytest.mark.parametrize("faixa", FAIXAS)
def test_recall_minimo_por_faixa(metricas, faixa):
    recall = metricas[f"recall_{faixa}"]
    assert recall >= RECALL_MINIMO_POR_FAIXA, (
        f"Recall da faixa '{faixa}' {recall:.3f} abaixo de {RECALL_MINIMO_POR_FAIXA}"
    )


def test_erros_graves_raros(metricas):
    taxa = metricas["erros_graves"]
    assert taxa <= ERROS_GRAVES_MAXIMO, (
        f"Erros graves {taxa:.1%} acima de {ERROS_GRAVES_MAXIMO:.0%}"
    )


def test_probabilidades_validas(classificador, golden_dataset):
    probabilidades = classificador.modelo.predict_proba(golden_dataset[classificador.atributos])
    assert set(classificador.modelo.classes_) == set(FAIXAS)
    assert ((probabilidades >= 0) & (probabilidades <= 1)).all()
    assert probabilidades.sum(axis=1) == pytest.approx(1.0)
