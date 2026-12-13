"""Carga do modelo de machine learning e predição da faixa de aluguel."""

import json
from pathlib import Path

import joblib
import pandas as pd

DIRETORIO_MODELO = Path(__file__).resolve().parent / "model"
ARQUIVO_MODELO = DIRETORIO_MODELO / "modelo_aluguel.pkl"
ARQUIVO_METADATA = DIRETORIO_MODELO / "metadata.json"


class ClassificadorAluguel:
    """Encapsula o pipeline treinado no notebook e seus metadados.

    O pipeline já contém o pré-processamento (one-hot e escalonamento),
    então recebe os dados exatamente como vêm do formulário.
    """

    def __init__(self, arquivo_modelo=ARQUIVO_MODELO, arquivo_metadata=ARQUIVO_METADATA):
        # Segurança: o pickle só é carregado de um caminho fixo dentro do repositório,
        # nunca de um arquivo enviado pelo usuário.
        self.pipeline = joblib.load(arquivo_modelo)
        with open(arquivo_metadata, encoding="utf-8") as arquivo:
            self.metadata = json.load(arquivo)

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
        faixa = str(self.pipeline.predict(entrada)[0])
        probabilidades = self.pipeline.predict_proba(entrada)[0]
        return {
            "faixa": faixa,
            "intervalo": self.faixas[faixa],
            "probabilidades": {
                str(classe): round(float(valor), 4)
                for classe, valor in zip(self.pipeline.classes_, probabilidades)
            },
        }

    def prever_lote(self, tabela):
        """Prevê as faixas de vários imóveis de uma vez (usado nos testes)."""
        return self.pipeline.predict(tabela[self.atributos])
