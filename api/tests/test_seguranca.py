"""Testes das proteções de segurança da aplicação."""

import shutil

import pytest

from app import criar_app
from modelo import PASTA_ARTEFATOS, ErroIntegridade, ModeloAluguel


@pytest.fixture(scope="module")
def cliente():
    app = criar_app()
    app.config["TESTING"] = True
    return app.test_client()


def test_respostas_tem_cabecalhos_de_seguranca(cliente):
    cabecalhos = cliente.get("/api/health").headers
    assert "frame-ancestors 'none'" in cabecalhos["Content-Security-Policy"]
    assert cabecalhos["X-Content-Type-Options"] == "nosniff"
    assert cabecalhos["Referrer-Policy"] == "no-referrer"


def test_cors_libera_o_front(cliente):
    resposta = cliente.get("/api/health", headers={"Origin": "http://127.0.0.1:8000"})
    assert resposta.headers["Access-Control-Allow-Origin"] == "http://127.0.0.1:8000"


def test_cors_libera_o_envio_do_formulario(cliente):
    # Antes do POST com JSON, o navegador pergunta à API se pode enviar (OPTIONS).
    resposta = cliente.options("/api/predict", headers={
        "Origin": "http://localhost:8000",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "Content-Type",
    })
    assert resposta.status_code == 200
    assert resposta.headers["Access-Control-Allow-Origin"] == "http://localhost:8000"
    assert resposta.headers["Access-Control-Allow-Headers"] == "Content-Type"


def test_cors_bloqueia_outro_site(cliente):
    resposta = cliente.get("/api/health", headers={"Origin": "http://site-malicioso.com"})
    assert "Access-Control-Allow-Origin" not in resposta.headers


def test_requisicao_muito_grande_e_recusada(cliente):
    resposta = cliente.post("/api/predict", data="x" * 20_000, content_type="application/json")
    assert resposta.status_code == 413


def test_modelo_alterado_nao_e_carregado(tmp_path):
    # Copio os artefatos para uma pasta temporária e altero um byte do .pkl.
    for nome in ("modelo_aluguel.pkl", "metadata.json"):
        shutil.copy(PASTA_ARTEFATOS / nome, tmp_path / nome)
    with open(tmp_path / "modelo_aluguel.pkl", "ab") as arquivo:
        arquivo.write(b"\x00")

    with pytest.raises(ErroIntegridade):
        ModeloAluguel(tmp_path)
