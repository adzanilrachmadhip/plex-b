import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64


class PCAAnalysis:
    """
    PLEx-B Layer 2: Analisis PCA
    Melakukan reduksi dimensi dan analisis variance
    """

    def __init__(self, n_components=None):
        self.n_components = n_components
        self.pca = None

    def run_pca(self, X):
        if self.n_components is None:
            pca_full = PCA()
            pca_full.fit(X)

            cumsum_variance = np.cumsum(pca_full.explained_variance_ratio_)
            n_optimal = int(np.argmax(cumsum_variance >= 0.80) + 1)

            self.pca = PCA(n_components=n_optimal)
        else:
            self.pca = PCA(n_components=self.n_components)

        X_pca = self.pca.fit_transform(X)

        return {
            'transformed_data': X_pca,
            'n_components': int(self.pca.n_components_),
            'explained_variance': self.pca.explained_variance_.tolist(),
            'explained_variance_ratio': self.pca.explained_variance_ratio_.tolist(),
            'cumulative_variance': np.cumsum(self.pca.explained_variance_ratio_).tolist(),
            'components': self.pca.components_.tolist()
        }

    def get_variance_explained(self):
        if self.pca is None:
            raise Exception("PCA belum di-fit. Jalankan run_pca() terlebih dahulu.")

        variance_info = []
        for i, (var, var_ratio) in enumerate(zip(
            self.pca.explained_variance_,
            self.pca.explained_variance_ratio_
        )):
            variance_info.append({
                'component': f'PC{i+1}',
                'variance': float(var),
                'variance_ratio': float(var_ratio),
                'variance_percentage': float(var_ratio * 100)
            })

        return {
            'components': variance_info,
            'total_variance_explained': float(sum(self.pca.explained_variance_ratio_) * 100)
        }

    def create_scree_plot(self):
        if self.pca is None:
            raise Exception("PCA belum di-fit. Jalankan run_pca() terlebih dahulu.")

        fig, ax = plt.subplots(figsize=(10, 6))
        components = range(1, len(self.pca.explained_variance_ratio_) + 1)
        ax.plot(components, self.pca.explained_variance_ratio_, 'bo-', linewidth=2)
        ax.set_xlabel('Komponen Utama', fontsize=12)
        ax.set_ylabel('Proporsi Variance yang Dijelaskan', fontsize=12)
        ax.set_title('Scree Plot', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)

        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.read()).decode()
        plt.close()

        return image_base64

    def create_cumulative_variance_plot(self):
        if self.pca is None:
            raise Exception("PCA belum di-fit. Jalankan run_pca() terlebih dahulu.")

        fig, ax = plt.subplots(figsize=(10, 6))
        cumsum_variance = np.cumsum(self.pca.explained_variance_ratio_)
        components = range(1, len(cumsum_variance) + 1)

        ax.plot(components, cumsum_variance, 'ro-', linewidth=2)
        ax.axhline(y=0.80, color='g', linestyle='--', label='80% Variance')
        ax.set_xlabel('Jumlah Komponen', fontsize=12)
        ax.set_ylabel('Variance Kumulatif yang Dijelaskan', fontsize=12)
        ax.set_title('Plot Variance Kumulatif', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)

        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        buffer.seek(0)
        image_base64 = base64.b64encode(buffer.read()).decode()
        plt.close()

        return image_base64
