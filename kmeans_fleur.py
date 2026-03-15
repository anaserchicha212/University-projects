import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Nombre de "fleurs" (échantillons)
n_samples = 150

# 1. Génération des données pour une fleur avec 4 caractéristiques
# Génération de valeurs aléatoires uniformes entre 1 et 100
np.random.seed(42) # Pour obtenir toujours les mêmes valeurs aléatoires à chaque exécution
data = np.random.uniform(1, 100, size=(n_samples, 4))

# Noms des caractéristiques
features = [
    "Petal Length", 
    "Petal Width", 
    "Sepal Length", 
    "Sepal Width"
]

# Les 6 paires possibles de caractéristiques parmi 4
pairs = [
    (0, 1), # Petal Length vs Petal Width
    (0, 2), # Petal Length vs Sepal Length
    (0, 3), # Petal Length vs Sepal Width
    (1, 2), # Petal Width vs Sepal Length
    (1, 3), # Petal Width vs Sepal Width
    (2, 3)  # Sepal Length vs Sepal Width
]

def plot_kmeans_for_k(data, k):
    """Calcule le K-Means et affiche les subplots pour un k donné."""
    
    # 2. Application du clustering K-means avec k clusters
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(data)
    centroids = kmeans.cluster_centers_

    # 3. Visualisation des clusters par paires de caractéristiques
    # Création d'une grille 2x3 pour afficher les 6 graphiques
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle(f'Clustering K-means pour k={k} avec différentes paires de caractéristiques', fontsize=16)
    
    # Aplatir le tableau d'axes pour itérer plus facilement
    axes = axes.flatten()

    for i, (idx1, idx2) in enumerate(pairs):
        ax = axes[i]
        
        # Nuage de points (scatter plot) des données, coloré selon le cluster
        # On utilise une carte de couleurs ("cmap") qui s'accorde bien (ex: tab10)
        ax.scatter(data[:, idx1], data[:, idx2], c=labels, cmap='tab10', s=30)
        
        # Affichage des centroïdes (losange noir)
        ax.scatter(centroids[:, idx1], centroids[:, idx2], marker='D', color='black', s=60, label='Centroïdes' if i == 0 else "")
        
        # Configuration des axes
        ax.set_title(f'Clustering ({features[idx1]} vs {features[idx2]})', fontsize=10)
        ax.set_xlabel(features[idx1])
        ax.set_ylabel(features[idx2])
        
        # Limites fixées entre 0 et 100 pour correspondre à vos caractéristiques
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)

    # Ajout d'une légende globale
    fig.legend(loc='lower center', ncol=3)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95]) # Laisse de la place au titre
    plt.show()

# Répéter la même chose pour k=2, k=3 et k=4
for k in [2, 3, 4]:
    plot_kmeans_for_k(data, k)
