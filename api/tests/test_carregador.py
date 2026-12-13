"""Testes da carga dos artefatos exportados pelo notebook."""

import pytest

from ml import FAIXAS, Carregador

COLUNAS_ESPERADAS = [
    "cidade", "area", "quartos", "banheiros", "vagas", "andar",
    "pet", "mobiliado", "condominio", "iptu", "faixa",
]


@pytest.fixture(scope="module")
def carregador():
    return Carregador()


def test_golden_dataset_completo(carregador):
    golden = carregador.carregar_dados("golden_dataset.csv")
    assert len(golden) == 1032
    assert list(golden.columns) == COLUNAS_ESPERADAS
    assert not golden.isna().any().any()


def test_golden_dataset_tem_as_tres_faixas_equilibradas(carregador):
    golden = carregador.carregar_dados("golden_dataset.csv")
    proporcoes = golden["faixa"].value_counts(normalize=True)
    assert set(proporcoes.index) == set(FAIXAS)
    assert proporcoes.min() > 0.30


def test_metadata_coerente_com_o_modelo(carregador):
    metadata = carregador.carregar_metadata()
    modelo = carregador.carregar_modelo()
    assert set(metadata["faixas"]) == set(modelo.classes_)
    assert metadata["atributos"][0] == "cidade"
    assert len(metadata["cidades"]) == 5
