"""Cálculo das métricas usadas nos critérios de aceitação do modelo."""

from sklearn.metrics import accuracy_score, f1_score, recall_score

FAIXAS = ["economico", "medio", "alto"]


class Avaliador:
    """Mede um modelo em um conjunto rotulado (mesma lógica da função avaliar do notebook)."""

    def __init__(self, faixas=FAIXAS):
        self.faixas = list(faixas)

    def avaliar(self, modelo, X, y):
        """Devolve acurácia, F1 macro, recall de cada faixa e a taxa de erros graves."""
        previsto = modelo.predict(X)
        recalls = recall_score(y, previsto, labels=self.faixas, average=None)
        return {
            "acuracia": accuracy_score(y, previsto),
            "f1_macro": f1_score(y, previsto, labels=self.faixas, average="macro"),
            **{f"recall_{faixa}": valor for faixa, valor in zip(self.faixas, recalls)},
            "erros_graves": self.taxa_erros_graves(y, previsto),
        }

    def taxa_erros_graves(self, reais, previstos):
        """Proporção de imóveis da faixa mais barata previstos na mais cara, ou o contrário."""
        menor, maior = self.faixas[0], self.faixas[-1]
        graves = [
            {real, previsto} == {menor, maior} for real, previsto in zip(reais, previstos)
        ]
        return sum(graves) / len(graves)
