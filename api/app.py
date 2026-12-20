"""API Flask do PrediCasa: recebe os dados do imóvel e devolve a faixa prevista pelo modelo.

A tela fica em outro repositório: github.com/henriquexaud/predicasa-front
"""

import os

from flask import Flask, jsonify, request

from modelo import ModeloAluguel
from validacao import ErroValidacao, validar_imovel

# Sites que podem chamar a API pelo navegador (o front-end).
ORIGENS_PERMITIDAS = os.environ.get(
    "ORIGENS_PERMITIDAS", "http://127.0.0.1:8000,http://localhost:8000"
).split(",")


def criar_app():
    """Cria a aplicação Flask. O modelo é carregado uma única vez, na inicialização."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024  # requisições pequenas bastam
    modelo = ModeloAluguel()

    @app.after_request
    def cabecalhos_de_seguranca(resposta):
        # Recomendações do OWASP: só carregar arquivos do próprio site, não deixar
        # a página ser aberta dentro de outro site (clickjacking) e não deixar o
        # navegador "adivinhar" o tipo do conteúdo.
        resposta.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
        resposta.headers["X-Content-Type-Options"] = "nosniff"
        resposta.headers["Referrer-Policy"] = "no-referrer"

        # CORS: o front roda em outro endereço, então a API diz quais sites podem
        # chamá-la. Só os da lista; qualquer outro site é bloqueado pelo navegador.
        origem = request.headers.get("Origin")
        if origem in ORIGENS_PERMITIDAS:
            resposta.headers["Access-Control-Allow-Origin"] = origem
            resposta.headers["Access-Control-Allow-Headers"] = "Content-Type"
            resposta.headers["Vary"] = "Origin"
        return resposta

    @app.get("/api/health")
    def saude():
        return jsonify({
            "status": "ok",
            "algoritmo": modelo.metadata["algoritmo"],
            "metricas_teste": modelo.metadata["metricas_teste"],
            "treinado_em": modelo.metadata["treinado_em"],
        })

    @app.post("/api/predict")
    def prever():
        # Os dados recebidos não são gravados em disco nem em log.
        try:
            imovel = validar_imovel(request.get_json(silent=True), modelo.cidades)
        except ErroValidacao as erro:
            return jsonify({"erro": str(erro)}), 400
        return jsonify(modelo.prever(imovel))

    return app


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    porta = int(os.environ.get("PORT", "5000"))
    criar_app().run(host="127.0.0.1", port=porta, debug=debug)
