import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64


class ClusteringAnalysis:
    """
    PLEx-B Layer 3: K-Means Clustering
    Melakukan clustering dan analisis profil
    """

    def __init__(self):
        self.kmeans = None
        self.k_range = range(2, 11)

    def determine_optimal_k(self, X):
        inertias = []
        silhouette_scores = []

        for k in self.k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X)
            inertias.append(float(kmeans.inertia_))
            silhouette_scores.append(float(silhouette_score(X, kmeans.labels_)))

        # Pilih k dengan silhouette score tertinggi sebagai optimal
        best_idx = int(np.argmax(silhouette_scores))
        optimal_k = list(self.k_range)[best_idx]

        return {
            'k_values': list(self.k_range),
            'inertias': inertias,
            'silhouette_scores': silhouette_scores,
            'optimal_k': optimal_k
        }

    def run_clustering(self, X, k):
        self.kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = self.kmeans.fit_predict(X)

        silhouette_avg = float(silhouette_score(X, labels))

        unique, counts = np.unique(labels, return_counts=True)
        cluster_sizes = {int(u): int(c) for u, c in zip(unique, counts)}

        return {
            'labels': labels.tolist(),
            'cluster_centers': self.kmeans.cluster_centers_.tolist(),
            'silhouette_score': silhouette_avg,
            'inertia': float(self.kmeans.inertia_),
            'n_clusters': k,
            'cluster_sizes': cluster_sizes
        }

    def create_elbow_plot(self, optimal_k_data):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        k_values = optimal_k_data['k_values']
        inertias = optimal_k_data['inertias']
        silhouette_scores = optimal_k_data['silhouette_scores']
        optimal_k = optimal_k_data['optimal_k']

        ax1.plot(k_values, inertias, 'bo-', linewidth=2, markersize=8)
        ax1.set_xlabel('Jumlah Cluster (k)', fontsize=12)
        ax1.set_ylabel('Inertia (Within-Cluster Sum of Squares)', fontsize=12)
        ax1.set_title('Metode Elbow', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.axvline(x=optimal_k, color='r', linestyle='--', label=f'Optimal k={optimal_k}')
        ax1.legend()

        ax2.plot(k_values, silhouette_scores, 'go-', linewidth=2, markersize=8)
        ax2.set_xlabel('Jumlah Cluster (k)', fontsize=12)
        ax2.set_ylabel('Silhouette Score', fontsize=12)
        ax2.set_title('Analisis Silhouette', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.axvline(x=optimal_k, color='r', linestyle='--', label=f'Optimal k={optimal_k}')
        ax2.legend()

        plt.tight_layout()

        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.read()).decode()
        plt.close()

        return image_base64

    def create_cluster_scatter(self, X, labels):
        fig, ax = plt.subplots(figsize=(10, 8))

        scatter = ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis',
                             s=50, alpha=0.6, edgecolors='w', linewidth=0.5)

        if self.kmeans is not None:
            centers = self.kmeans.cluster_centers_
            ax.scatter(centers[:, 0], centers[:, 1], c='red', s=200,
                       alpha=0.8, marker='X', edgecolors='black', linewidth=2,
                       label='Centroid')

        ax.set_xlabel('PC1', fontsize=12)
        ax.set_ylabel('PC2', fontsize=12)
        ax.set_title('Visualisasi Cluster (Ruang PCA 2D)', fontsize=14, fontweight='bold')
        ax.legend()
        plt.colorbar(scatter, label='Cluster')
        ax.grid(True, alpha=0.3)

        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.read()).decode()
        plt.close()

        return image_base64

    def profile_clusters(self, original_data, labels, feature_cols):
        df = original_data.copy()
        df['cluster'] = labels

        profiles = []
        for cluster_id in sorted(df['cluster'].unique()):
            cluster_data = df[df['cluster'] == cluster_id]

            profile = {
                'cluster_id': int(cluster_id),
                'size': int(len(cluster_data)),
                'percentage': float(len(cluster_data) / len(df) * 100),
                'mean_values': {k: float(v) for k, v in cluster_data[feature_cols].mean().to_dict().items()},
                'std_values': {k: float(v) for k, v in cluster_data[feature_cols].std().to_dict().items()}
            }

            profiles.append(profile)

        return profiles
