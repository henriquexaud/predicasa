"""API Flask do PrediCasa: serve a página e as predições do modelo embarcado."""

import os

from flask import Flask, jsonify, render_template, request

from ml import ClassificadorAluguel
from validacao import ErroValidacao, validar_imovel


def criar_app(classificador=None):
    """Cria a aplicação Flask. O modelo é carregado uma única vez, na inicialização."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024  # requisições pequenas bastam
    modelo = classificador or ClassificadorAluguel.carregar()

    @app.get("/")
    def pagina_inicial():
        return render_template("index.html", cidades=modelo.cidades)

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
