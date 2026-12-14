"""Carga do modelo treinado no notebook e previsão da faixa de aluguel."""

import hashlib
import json
import pickle  # nosec B403
from pathlib import Path

import pandas as pd

PASTA_ARTEFATOS = Path(__file__).resolve().parent / "artefatos"


class ErroIntegridade(RuntimeError):
    """O arquivo do modelo não confere com o hash registrado pelo notebook."""


def calcular_sha256(caminho):
    """Calcula o hash SHA-256 de um arquivo (a "impressão digital" dele)."""
    return hashlib.sha256(Path(caminho).read_bytes()).hexdigest()


class ModeloAluguel:
    """Carrega o pipeline exportado pelo notebook e faz as previsões.

    O pipeline já inclui o tratamento dos dados (one-hot e escala), então
    recebe os dados do jeito que vêm do formulário.
    """

    def __init__(self, pasta=PASTA_ARTEFATOS):
        pasta = Path(pasta)
        with open(pasta / "metadata.json", encoding="utf-8") as arquivo:
            self.metadata = json.load(arquivo)

        # Abrir um pickle alterado ou de origem desconhecida pode executar código
        # malicioso. Por isso o arquivo só é carregado da pasta do repositório e
        # depois de conferir que o hash dele é o mesmo que o notebook registrou.
        # (O "nosec" avisa o bandit que esse risco já foi tratado.)
        caminho_modelo = pasta / "modelo_aluguel.pkl"
        if calcular_sha256(caminho_modelo) != self.metadata.get("sha256_modelo"):
            raise ErroIntegridade(
                "O arquivo do modelo foi alterado ou corrompido: o hash SHA-256 "
                "não confere com o metadata.json. Exporte o modelo de novo pelo notebook."
            )
        with open(caminho_modelo, "rb") as arquivo:
            self.pipeline = pickle.load(arquivo)  # nosec B301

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
