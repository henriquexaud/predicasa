"""Carga dos artefatos gerados pelo notebook: modelo, metadados e golden dataset."""

import json
import pickle
from pathlib import Path

import pandas as pd

DIRETORIO_ARTEFATOS = Path(__file__).resolve().parent.parent / "artefatos"


class Carregador:
    """Única classe que lê arquivos do disco.

    Segurança: desserializar um pickle pode executar código, então o modelo só é
    carregado de dentro da pasta de artefatos do repositório, nunca de um arquivo
    enviado por usuário.
    """

    def __init__(self, diretorio=DIRETORIO_ARTEFATOS):
        self.diretorio = Path(diretorio)

    def carregar_modelo(self, nome_arquivo="modelo_aluguel.pkl"):
        """Desserializa o pipeline treinado (pré-processamento + modelo)."""
        with open(self.diretorio / nome_arquivo, "rb") as arquivo:
            return pickle.load(arquivo)

    def carregar_metadata(self, nome_arquivo="metadata.json"):
        """Lê as faixas, atributos, cidades e métricas registradas no treino."""
        with open(self.diretorio / nome_arquivo, encoding="utf-8") as arquivo:
            return json.load(arquivo)

    def carregar_dados(self, nome_arquivo="golden_dataset.csv"):
        """Lê um conjunto de dados rotulado, como o golden dataset."""
        return pd.read_csv(self.diretorio / nome_arquivo)
