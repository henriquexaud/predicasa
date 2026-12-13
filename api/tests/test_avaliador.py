"""Testes unitários da classe Avaliador, com modelos falsos de resultado conhecido."""

import pytest

from ml import Avaliador

REAIS = ["economico", "economico", "medio", "medio", "alto", "alto"]


class ModeloFixo:
    """Modelo falso que devolve sempre as mesmas previsões."""

    def __init__(self, previsoes):
        self.previsoes = previsoes

    def predict(self, X):
        return self.previsoes


def test_modelo_perfeito():
    metricas = Avaliador().avaliar(ModeloFixo(REAIS), None, REAIS)
    assert metricas["acuracia"] == 1
    assert metricas["f1_macro"] == 1
    assert metricas["erros_graves"] == 0


def test_erro_entre_faixas_vizinhas_nao_e_grave():
    previstos = ["medio", "economico", "medio", "medio", "alto", "medio"]
    metricas = Avaliador().avaliar(ModeloFixo(previstos), None, REAIS)
    assert metricas["acuracia"] == pytest.approx(4 / 6)
    assert metricas["recall_economico"] == pytest.approx(0.5)
    assert metricas["erros_graves"] == 0


def test_erro_grave_e_contado():
    previstos = ["alto", "economico", "medio", "medio", "economico", "alto"]
    metricas = Avaliador().avaliar(ModeloFixo(previstos), None, REAIS)
    assert metricas["erros_graves"] == pytest.approx(2 / 6)
