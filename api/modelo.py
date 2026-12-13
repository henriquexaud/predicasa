"""Carga do modelo treinado no notebook e previsão da faixa de aluguel."""

import json
import pickle
from pathlib import Path

import pandas as pd

PASTA_ARTEFATOS = Path(__file__).resolve().parent / "artefatos"


class ModeloAluguel:
    """Carrega o pipeline exportado pelo notebook e faz as previsões.

    O pipeline já inclui o tratamento dos dados (one-hot e escala), então
    recebe os dados do jeito que vêm do formulário.
    """

    def __init__(self, pasta=PASTA_ARTEFATOS):
        # O pickle só é carregado da pasta do próprio repositório: abrir um
        # pickle de origem desconhecida pode executar código malicioso.
        with open(pasta / "modelo_aluguel.pkl", "rb") as arquivo:
            self.pipeline = pickle.load(arquivo)
        with open(pasta / "metadata.json", encoding="utf-8") as arquivo:
            self.metadata = json.load(arquivo)

    @property
    def atributos(self):
        return self.metadata["atributos"]

    @property
    def cidades(self):
        return self.metadata["cidades"]

    def prever(self, imovel):
        """Recebe um dicionário com os dados de um imóvel e devolve a faixa prevista."""
        entrada = pd.DataFrame([imovel], columns=self.atributos)
        faixa = str(self.pipeline.predict(entrada)[0])
        return {"faixa": faixa, "intervalo": self.metadata["faixas"][faixa]}

    def prever_varios(self, tabela):
        """Prevê a faixa de vários imóveis de uma vez (usado no teste do modelo)."""
        return self.pipeline.predict(tabela[self.atributos])
