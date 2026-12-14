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


@pytest.mark.parametrize("rota", ["/", "/api/health"])
def test_respostas_tem_cabecalhos_de_seguranca(cliente, rota):
    cabecalhos = cliente.get(rota).headers
    assert "frame-ancestors 'none'" in cabecalhos["Content-Security-Policy"]
    assert cabecalhos["X-Content-Type-Options"] == "nosniff"
    assert cabecalhos["Referrer-Policy"] == "no-referrer"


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
