"""Teste de desempenho do modelo.

Todos os modelos passam pela mesma régua, com os quatro critérios da seção 1
do notebook, medidos no conjunto de teste (api/artefatos/dados_teste.csv),
que nenhum deles viu no treino.

1. O SVM, que é o modelo exportado, passa.
2. Os outros algoritmos da linha base (KNN, Árvore e Naive Bayes) são
   treinados com os mesmos dados e não atingem 70% de acurácia. Esses testes
   FALHAM de propósito: a régua barra modelos mais fracos.

Para uma saída limpa: `pytest api/tests/test_modelo.py -v -s --tb=no -rN --no-header`
(o -s mostra a acurácia de cada modelo ao lado do resultado).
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

FAIXAS = ["economico", "medio", "alto"]

# Critérios definidos na seção 1 do notebook
ACURACIA_MINIMA = 0.70
F1_MACRO_MINIMO = 0.70
RECALL_MINIMO = 0.55
ERROS_GRAVES_MAXIMO = 0.02  # imóvel econômico previsto como alto, ou o contrário


def reprovacoes(reais, previstas):
    """Aplica a régua e devolve a lista de critérios que o modelo não atingiu."""
    reais, previstas = np.asarray(reais), np.asarray(previstas)
    falhas = []
    acuracia = accuracy_score(reais, previstas)
    print(f"acurácia {acuracia:.1%}", end=" ")  # aparece no terminal com -s
    if acuracia < ACURACIA_MINIMA:
        falhas.append(f"acurácia {acuracia:.1%} abaixo de {ACURACIA_MINIMA:.0%}")
    f1 = f1_score(reais, previstas, average="macro")
    if f1 < F1_MACRO_MINIMO:
        falhas.append(f"F1 macro {f1:.1%} abaixo de {F1_MACRO_MINIMO:.0%}")
    recalls = recall_score(reais, previstas, labels=FAIXAS, average=None)
    for faixa, recall in zip(FAIXAS, recalls):
        if recall < RECALL_MINIMO:
            falhas.append(f"recall da faixa {faixa} {recall:.1%} abaixo de {RECALL_MINIMO:.0%}")
    graves = (((reais == "economico") & (previstas == "alto"))
              | ((reais == "alto") & (previstas == "economico"))).mean()
    if graves > ERROS_GRAVES_MAXIMO:
        falhas.append(f"erros graves {graves:.1%} acima de {ERROS_GRAVES_MAXIMO:.0%}")
    return falhas


# ---------- 1. O modelo exportado passa ----------

@pytest.fixture(scope="module")
def dados_teste():
    return pd.read_csv(PASTA_ARTEFATOS / "dados_teste.csv")


def test_svm(dados_teste):
    previstas = ModeloAluguel().prever_varios(dados_teste)
    falhas = reprovacoes(dados_teste["faixa"], previstas)
    assert not falhas, "SVM reprovado: " + "; ".join(falhas)


# ---------- 2. Modelos mais fracos são reprovados ----------

CSV = Path(__file__).resolve().parents[2] / "data" / "houses_to_rent.csv"
NUMERICOS = ["area", "quartos", "banheiros", "vagas", "andar",
             "pet", "mobiliado", "condominio", "iptu"]

MODELOS_MAIS_FRACOS = {
    "KNN": KNeighborsClassifier(),
    "Arvore": DecisionTreeClassifier(random_state=42),
    "NaiveBayes": GaussianNB(),
}


@pytest.fixture(scope="module")
def treino_teste(dados_teste):
    # Mesma preparação e mesma separação (semente 42) das seções 5 e 6 do notebook
    dados = pd.read_csv(CSV).rename(columns={
        "city": "cidade", "rooms": "quartos", "bathroom": "banheiros",
        "parking spaces": "vagas", "floor": "andar", "animal": "pet",
        "furniture": "mobiliado", "hoa (R$)": "condominio",
        "rent amount (R$)": "aluguel", "property tax (R$)": "iptu",
    }).drop_duplicates()
    dados["andar"] = dados["andar"].replace("-", "0").astype(int)
    dados["pet"] = (dados["pet"] == "acept").astype(int)
    dados["mobiliado"] = (dados["mobiliado"] == "furnished").astype(int)
    for coluna, limite in {"area": 1000, "condominio": 15000, "iptu": 10000, "andar": 51}.items():
        dados = dados[dados[coluna] <= limite]
    limites = dados["aluguel"].quantile([1 / 3, 2 / 3]).round(-2)
    dados["faixa"] = pd.cut(dados["aluguel"], bins=[-np.inf, *limites, np.inf],
                            labels=FAIXAS).astype(str)
    X_treino, X_teste, y_treino, y_teste = train_test_split(
        dados[["cidade"] + NUMERICOS], dados["faixa"],
        test_size=0.20, stratify=dados["faixa"], random_state=42,
    )
    # Confere que o teste é o mesmo em que o SVM foi medido
    assert len(X_teste) == len(dados_teste)
    return X_treino, X_teste, y_treino, y_teste


# Cada modelo mais fraco passa pela mesma régua do SVM. Eles não atingem,
# então esses testes FALHAM de propósito: é a régua barrando modelos piores.
# O CI do GitHub não roda esses três (marca "demonstracao"); no terminal eles aparecem.
@pytest.mark.demonstracao
@pytest.mark.parametrize("nome", MODELOS_MAIS_FRACOS)
def test_modelo_fraco(treino_teste, nome):
    X_treino, X_teste, y_treino, y_teste = treino_teste
    pipeline = Pipeline([
        ("preprocessamento", ColumnTransformer([
            ("cidade", OneHotEncoder(handle_unknown="ignore"), ["cidade"]),
            ("numericos", "passthrough", NUMERICOS),
        ])),
        ("modelo", MODELOS_MAIS_FRACOS[nome]),
    ])
    pipeline.fit(X_treino, y_treino)
    falhas = reprovacoes(y_teste, pipeline.predict(X_teste))
    assert not falhas, f"{nome} reprovado: " + "; ".join(falhas)
