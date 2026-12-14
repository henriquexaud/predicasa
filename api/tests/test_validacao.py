"""Testes de unidade da validação, montados com as técnicas funcionais da disciplina de Teste.

- Análise do valor limite: para cada campo com faixa [mínimo, máximo], testo o mínimo
  e o máximo (devem passar) e os valores logo fora, mínimo - 1 e máximo + 1 (devem falhar).
- Classes de equivalência: um caso por classe inválida (texto, decimal, vazio, cidade
  fora da lista, campo ausente), sem misturar duas classes inválidas no mesmo caso.
"""

import pytest

from validacao import CAMPOS_NUMERICOS, ErroValidacao, validar_imovel

CIDADES = ["Campinas", "São Paulo"]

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

LIMITES_VALIDOS = [
    (campo, valor)
    for campo, (_, minimo, maximo) in CAMPOS_NUMERICOS.items()
    for valor in (minimo, maximo)
]
LIMITES_INVALIDOS = [
    (campo, valor)
    for campo, (_, minimo, maximo) in CAMPOS_NUMERICOS.items()
    for valor in (minimo - 1, maximo + 1)
]


def test_imovel_valido_passa():
    assert validar_imovel(IMOVEL_VALIDO, CIDADES) == IMOVEL_VALIDO


@pytest.mark.parametrize("campo, valor", LIMITES_VALIDOS)
def test_valor_no_limite_e_aceito(campo, valor):
    assert validar_imovel({**IMOVEL_VALIDO, campo: valor}, CIDADES)[campo] == valor


@pytest.mark.parametrize("campo, valor", LIMITES_INVALIDOS)
def test_valor_logo_fora_do_limite_e_recusado(campo, valor):
    with pytest.raises(ErroValidacao, match="deve estar entre"):
        validar_imovel({**IMOVEL_VALIDO, campo: valor}, CIDADES)


@pytest.mark.parametrize(
    "alteracao, mensagem",
    [
        ({"area": "grande"}, "numérico"),
        ({"area": 70.5}, "inteiro"),
        ({"area": None}, "numérico"),
        ({"cidade": "Recife"}, "Cidade inválida"),
    ],
)
def test_classes_invalidas_sao_recusadas(alteracao, mensagem):
    with pytest.raises(ErroValidacao, match=mensagem):
        validar_imovel({**IMOVEL_VALIDO, **alteracao}, CIDADES)


def test_campo_ausente_e_recusado():
    incompleto = {campo: valor for campo, valor in IMOVEL_VALIDO.items() if campo != "quartos"}
    with pytest.raises(ErroValidacao, match="Quartos"):
        validar_imovel(incompleto, CIDADES)


def test_corpo_que_nao_e_dicionario_e_recusado():
    with pytest.raises(ErroValidacao, match="JSON"):
        validar_imovel(["não", "é", "um", "objeto"], CIDADES)
