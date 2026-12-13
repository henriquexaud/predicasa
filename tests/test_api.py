"""Testes da API Flask: rotas respondem e entradas inválidas são recusadas."""

import pytest

from app import criar_app

IMOVEL_VALIDO = {
    "cidade": "São Paulo",
    "area": 70,
    "quartos": 2,
    "banheiros": 2,
    "vagas": 1,
    "andar": 8,
    "pet": 1,
    "mobiliado": 0,
    "condominio": 900,
    "iptu": 150,
}


@pytest.fixture(scope="module")
def cliente():
    app = criar_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_pagina_inicial(cliente):
    resposta = cliente.get("/")
    assert resposta.status_code == 200
    assert "PrediCasa" in resposta.get_data(as_text=True)


def test_health(cliente):
    resposta = cliente.get("/api/health")
    assert resposta.status_code == 200
    assert resposta.get_json()["status"] == "ok"


def test_predicao_valida(cliente):
    resposta = cliente.post("/api/predict", json=IMOVEL_VALIDO)
    assert resposta.status_code == 200
    corpo = resposta.get_json()
    assert corpo["faixa"] in {"economico", "medio", "alto"}
    assert sum(corpo["probabilidades"].values()) == pytest.approx(1.0, abs=1e-3)
    assert set(corpo["intervalo"]) == {"min", "max"}


def test_imovel_grande_e_caro_e_alto(cliente):
    cobertura = {**IMOVEL_VALIDO, "area": 300, "quartos": 4, "banheiros": 5, "vagas": 4,
                 "condominio": 3500, "iptu": 1200}
    assert cliente.post("/api/predict", json=cobertura).get_json()["faixa"] == "alto"


def test_imovel_pequeno_e_simples_e_economico(cliente):
    kitnet = {**IMOVEL_VALIDO, "cidade": "Campinas", "area": 30, "quartos": 1, "banheiros": 1,
              "vagas": 0, "andar": 1, "condominio": 150, "iptu": 20}
    assert cliente.post("/api/predict", json=kitnet).get_json()["faixa"] == "economico"


@pytest.mark.parametrize(
    "alteracao",
    [
        {"area": -10},
        {"area": "grande"},
        {"quartos": 2.5},
        {"cidade": "Recife"},
        {"pet": 3},
        {"iptu": None},
    ],
)
def test_entradas_invalidas_retornam_400(cliente, alteracao):
    resposta = cliente.post("/api/predict", json={**IMOVEL_VALIDO, **alteracao})
    assert resposta.status_code == 400
    assert "erro" in resposta.get_json()


def test_campo_ausente_retorna_400(cliente):
    incompleto = {chave: valor for chave, valor in IMOVEL_VALIDO.items() if chave != "area"}
    resposta = cliente.post("/api/predict", json=incompleto)
    assert resposta.status_code == 400
    assert "Área" in resposta.get_json()["erro"]


def test_corpo_que_nao_e_json_retorna_400(cliente):
    resposta = cliente.post("/api/predict", data="texto", content_type="text/plain")
    assert resposta.status_code == 400
