"""Mostra que a régua do PyTest barra modelos mais fracos.

Refaz a preparação e a separação treino/teste do notebook (mesma semente),
treina alguns modelos da linha base e passa todos pelos mesmos critérios de
test_modelo.py. O SVM exportado passa; os outros são reprovados.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from modelo import PASTA_ARTEFATOS, ModeloAluguel
from test_modelo import (
    ACURACIA_MINIMA,
    ERROS_GRAVES_MAXIMO,
    F1_MACRO_MINIMO,
    FAIXAS,
    RECALL_MINIMO,
)

SEED = 42
CSV = Path(__file__).resolve().parents[2] / "data" / "houses_to_rent.csv"
ATRIBUTOS_NUMERICOS = ["area", "quartos", "banheiros", "vagas", "andar",
                       "pet", "mobiliado", "condominio", "iptu"]
ATRIBUTOS = ["cidade"] + ATRIBUTOS_NUMERICOS

# Modelos da linha base do notebook, com parâmetros padrão e dados originais
MODELOS_ALTERNATIVOS = {
    "KNN": KNeighborsClassifier(),
    "Arvore": DecisionTreeClassifier(random_state=SEED),
    "NaiveBayes": GaussianNB(),
}


def criterios_reprovados(reais, previsoes):
    """Devolve a lista de critérios que o modelo não atendeu (vazia = aprovado)."""
    reprovados = []
    if accuracy_score(reais, previsoes) < ACURACIA_MINIMA:
        reprovados.append("acurácia")
    if f1_score(reais, previsoes, average="macro") < F1_MACRO_MINIMO:
        reprovados.append("F1 macro")
    recalls = recall_score(reais, previsoes, labels=FAIXAS, average=None)
    for faixa, recall in zip(FAIXAS, recalls):
        if recall < RECALL_MINIMO:
            reprovados.append(f"recall {faixa}")
    graves = ((reais == "economico") & (previsoes == "alto")) | (
        (reais == "alto") & (previsoes == "economico")
    )
    if graves.mean() > ERROS_GRAVES_MAXIMO:
        reprovados.append("erros graves")
    return reprovados


@pytest.fixture(scope="module")
def treino_teste():
    # Mesma preparação das seções 5 e 6 do notebook
    dados = pd.read_csv(CSV).rename(columns={
        "city": "cidade", "rooms": "quartos", "bathroom": "banheiros",
        "parking spaces": "vagas", "floor": "andar", "animal": "pet",
        "furniture": "mobiliado", "hoa (R$)": "condominio",
        "rent amount (R$)": "aluguel", "property tax (R$)": "iptu",
    })
    dados = dados.drop_duplicates().copy()
    dados["andar"] = dados["andar"].replace("-", "0").astype(int)
    dados["pet"] = (dados["pet"] == "acept").astype(int)
    dados["mobiliado"] = (dados["mobiliado"] == "furnished").astype(int)
    for coluna, limite in {"area": 1000, "condominio": 15000,
                           "iptu": 10000, "andar": 51}.items():
        dados = dados[dados[coluna] <= limite]
    limite_economico, limite_medio = dados["aluguel"].quantile([1 / 3, 2 / 3]).round(-2)
    dados["faixa"] = pd.cut(
        dados["aluguel"],
        bins=[-np.inf, limite_economico, limite_medio, np.inf],
        labels=FAIXAS,
    ).astype(str)
    return train_test_split(dados[ATRIBUTOS], dados["faixa"], test_size=0.20,
                            stratify=dados["faixa"], random_state=SEED)


def test_separacao_igual_a_do_notebook(treino_teste):
    # Garante que os modelos alternativos são medidos nos mesmos imóveis do SVM
    _, X_teste, _, y_teste = treino_teste
    refeito = X_teste.assign(faixa=y_teste).reset_index(drop=True)
    exportado = pd.read_csv(PASTA_ARTEFATOS / "dados_teste.csv")
    pd.testing.assert_frame_equal(refeito, exportado, check_dtype=False)


def test_modelo_exportado_e_aprovado():
    teste = pd.read_csv(PASTA_ARTEFATOS / "dados_teste.csv")
    previsoes = ModeloAluguel().prever_varios(teste)
    assert criterios_reprovados(teste["faixa"], previsoes) == []


@pytest.mark.parametrize("nome", MODELOS_ALTERNATIVOS)
def test_modelo_mais_fraco_e_barrado(treino_teste, nome):
    X_treino, X_teste, y_treino, y_teste = treino_teste
    pipeline = Pipeline([
        ("preprocessamento", ColumnTransformer([
            ("categorico", OneHotEncoder(handle_unknown="ignore"), ["cidade"]),
            ("numerico", "passthrough", ATRIBUTOS_NUMERICOS),
        ])),
        ("modelo", MODELOS_ALTERNATIVOS[nome]),
    ])
    pipeline.fit(X_treino, y_treino)
    reprovados = criterios_reprovados(y_teste, pipeline.predict(X_teste))
    print(f"{nome} reprovado em: {', '.join(reprovados)}")
    assert reprovados, f"{nome} atendeu a todos os critérios e deveria ter sido barrado"
