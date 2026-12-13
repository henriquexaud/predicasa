"""Validação dos dados de um imóvel recebidos pela API."""

# Regras de validação de cada campo numérico: (rótulo, mínimo, máximo).
# Todos são inteiros, e os limites seguem a faixa de valores vista no treino do modelo.
CAMPOS_NUMERICOS = {
    "area": ("Área (m²)", 10, 1000),
    "quartos": ("Quartos", 1, 13),
    "banheiros": ("Banheiros", 1, 10),
    "vagas": ("Vagas", 0, 12),
    "andar": ("Andar", 0, 51),
    "pet": ("Aceita pet", 0, 1),
    "mobiliado": ("Mobiliado", 0, 1),
    "condominio": ("Condomínio (R$)", 0, 15000),
    "iptu": ("IPTU mensal (R$)", 0, 10000),
}


class ErroValidacao(ValueError):
    """Entrada inválida enviada pelo cliente."""


def validar_imovel(dados, cidades_validas):
    """Confere tipos e intervalos e devolve um dicionário limpo, pronto para o modelo."""
    if not isinstance(dados, dict):
        raise ErroValidacao("Envie os dados do imóvel em formato JSON.")

    rotulos = {"cidade": "Cidade", **{campo: regra[0] for campo, regra in CAMPOS_NUMERICOS.items()}}
    faltando = [rotulo for campo, rotulo in rotulos.items() if campo not in dados]
    if faltando:
        raise ErroValidacao(f"Campos obrigatórios ausentes: {', '.join(faltando)}.")

    cidade = dados["cidade"]
    if cidade not in cidades_validas:
        raise ErroValidacao(f"Cidade inválida. Opções: {', '.join(cidades_validas)}.")

    imovel = {"cidade": cidade}
    for campo, (rotulo, minimo, maximo) in CAMPOS_NUMERICOS.items():
        valor = dados[campo]
        if isinstance(valor, bool):
            valor = int(valor)
        try:
            numero = float(valor)
        except (TypeError, ValueError):
            raise ErroValidacao(f"O campo '{rotulo}' deve ser numérico.") from None
        if not numero.is_integer():
            raise ErroValidacao(f"O campo '{rotulo}' deve ser um número inteiro.")
        if not minimo <= numero <= maximo:
            raise ErroValidacao(f"O campo '{rotulo}' deve estar entre {minimo} e {maximo}.")
        imovel[campo] = int(numero)
    return imovel
