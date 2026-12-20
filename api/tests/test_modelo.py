"""Teste de desempenho do modelo.

1. O modelo exportado (SVM) precisa atender aos critérios definidos na seção 1
   do notebook, medidos no conjunto de teste (api/artefatos/dados_teste.csv),
   que ele não viu no treino.
2. Os outros algoritmos da linha base são treinados com os mesmos dados e
   passam pela mesma régua. Eles não atingem 70%, então aparecem como XFAIL
   (falha esperada): a régua barra modelos mais fracos.

Rode com `pytest api/tests/test_modelo.py -v -s -rx` para ver as métricas e os motivos.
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


# ---------- 1. O modelo exportado passa ----------

@pytest.fixture(scope="module")
def dados_teste():
    return pd.read_csv(PASTA_ARTEFATOS / "dados_teste.csv")


@pytest.fixture(scope="module")
def previsoes(dados_teste):
    return ModeloAluguel().prever_varios(dados_teste)


def test_acuracia(dados_teste, previsoes):
    acuracia = accuracy_score(dados_teste["faixa"], previsoes)
    print(f"SVM: acurácia {acuracia:.3f}")
    assert acuracia >= ACURACIA_MINIMA, f"Acurácia {acuracia:.3f} abaixo de {ACURACIA_MINIMA}"


def test_f1_macro(dados_teste, previsoes):
    f1 = f1_score(dados_teste["faixa"], previsoes, average="macro")
    assert f1 >= F1_MACRO_MINIMO, f"F1 macro {f1:.3f} abaixo de {F1_MACRO_MINIMO}"


@pytest.mark.parametrize("faixa", FAIXAS)
def test_recall_por_faixa(dados_teste, previsoes, faixa):
    recalls = dict(zip(FAIXAS, recall_score(
        dados_teste["faixa"], previsoes, labels=FAIXAS, average=None
    )))
    assert recalls[faixa] >= RECALL_MINIMO, (
        f"Recall da faixa {faixa} {recalls[faixa]:.3f} abaixo de {RECALL_MINIMO}"
    )


def test_erros_graves(dados_teste, previsoes):
    reais = dados_teste["faixa"]
    graves = ((reais == "economico") & (previsoes == "alto")) | (
        (reais == "alto") & (previsoes == "economico")
    )
    assert graves.mean() <= ERROS_GRAVES_MAXIMO, (
        f"Erros graves {graves.mean():.1%} acima de {ERROS_GRAVES_MAXIMO:.0%}"
    )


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


# Como no notebook, cada modelo mais fraco precisa atingir a mesma régua do SVM.
# Eles não atingem: o teste falha, e essa falha é esperada (XFAIL), mostrando que a
# régua barra esses modelos. strict=True: se algum passar, o teste acusa erro.
@pytest.mark.parametrize("nome", [
    pytest.param(nome, marks=pytest.mark.xfail(
        strict=True, reason=f"{nome} abaixo de {ACURACIA_MINIMA:.0%}: modelo reprovado"))
    for nome in MODELOS_MAIS_FRACOS
])
def test_modelo_mais_fraco_atinge_a_regua(treino_teste, nome):
    X_treino, X_teste, y_treino, y_teste = treino_teste
    pipeline = Pipeline([
        ("preprocessamento", ColumnTransformer([
            ("cidade", OneHotEncoder(handle_unknown="ignore"), ["cidade"]),
            ("numericos", "passthrough", NUMERICOS),
        ])),
        ("modelo", MODELOS_MAIS_FRACOS[nome]),
    ])
    pipeline.fit(X_treino, y_treino)
    acuracia = accuracy_score(y_teste, pipeline.predict(X_teste))
    print(f"{nome}: acurácia {acuracia:.3f}")
    assert acuracia >= ACURACIA_MINIMA, f"Acurácia {acuracia:.3f} abaixo de {ACURACIA_MINIMA}"
