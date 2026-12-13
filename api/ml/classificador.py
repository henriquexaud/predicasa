"""Predição da faixa de aluguel com o modelo treinado no notebook."""

import pandas as pd

from ml.carregador import Carregador


class ClassificadorAluguel:
    """Recebe os dados de um imóvel e devolve a faixa prevista e as probabilidades.

    O pipeline já contém o pré-processamento (one-hot e escalonamento),
    então recebe os dados exatamente como vêm do formulário.
    """

    def __init__(self, modelo, metadata):
        self.modelo = modelo
        self.metadata = metadata

    @classmethod
    def carregar(cls, carregador=None):
        """Cria o classificador a partir dos artefatos salvos pelo notebook."""
        carregador = carregador or Carregador()
        return cls(carregador.carregar_modelo(), carregador.carregar_metadata())

    @property
    def atributos(self):
        return self.metadata["atributos"]

    @property
    def cidades(self):
        return self.metadata["cidades"]

    @property
    def faixas(self):
        return self.metadata["faixas"]

    def prever(self, imovel):
        """Recebe um dicionário com os atributos e devolve a faixa e as probabilidades."""
        entrada = pd.DataFrame([imovel], columns=self.atributos)
        faixa = str(self.modelo.predict(entrada)[0])
        probabilidades = self.modelo.predict_proba(entrada)[0]
        return {
            "faixa": faixa,
            "intervalo": self.faixas[faixa],
            "probabilidades": {
                str(classe): round(float(valor), 4)
                for classe, valor in zip(self.modelo.classes_, probabilidades)
            },
        }
