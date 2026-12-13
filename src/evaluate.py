import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def evaluate_model(model: KMeans, features: np.ndarray) -> dict:
    """
    Avalia o modelo treinado e retorna um dicionário com as métricas.

    Parâmetros:
        model: modelo KMeans treinado
        features: array numpy normalizado usado no treino

    Retorna:
        Dicionário com as chaves:
        - 'inertia': float — soma das distâncias quadráticas ao centróide mais próximo
        - 'silhouette_score': float — qualidade dos clusters (entre -1 e 1, maior é melhor)
        - 'n_clusters': int — número de clusters do modelo
    """
    inertia = round(model.inertia_, 4)
    sil = round(silhouette_score(features, model.labels_), 4)
    n_clusters = model.n_clusters

    return {
        "inertia": inertia,
        "silhouette_score": sil,
        "n_clusters": n_clusters,
    }
