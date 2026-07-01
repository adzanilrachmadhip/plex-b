import numpy as np


class NarrativeGenerator:
    """
    PLEx-B Layer 4: Narasi Interpretatif
    Menerjemahkan angka/statistik dari tiap layer analisis menjadi ringkasan
    berbahasa natural, berbasis threshold (tanpa perlu makna semantik variabel).
    """

    def quality_narrative(self, quality_metrics, outlier_percentage):
        rows = quality_metrics['total_rows']
        missing_pct = quality_metrics['missing_percentage']
        duplicates = quality_metrics['duplicates']

        parts = [f"Dataset ini berisi {rows} baris data."]

        if missing_pct == 0:
            parts.append("Tidak ditemukan missing value, sehingga tidak perlu imputasi tambahan.")
        elif missing_pct < 5:
            parts.append(
                f"Missing value tergolong kecil ({missing_pct:.1f}%) dan sudah ditangani "
                "otomatis lewat imputasi median."
            )
        else:
            parts.append(
                f"Missing value cukup tinggi ({missing_pct:.1f}%) — hasil imputasi median "
                "perlu dicek ulang agar tidak bias."
            )

        if duplicates == 0:
            parts.append("Tidak ada baris duplikat.")
        else:
            dup_pct = duplicates / rows * 100
            parts.append(
                f"Terdapat {duplicates} baris duplikat ({dup_pct:.1f}%) yang sudah dibuang "
                "sebelum analisis lebih lanjut."
            )

        if outlier_percentage < 5:
            parts.append(f"Outlier relatif sedikit ({outlier_percentage:.1f}%), data tergolong bersih untuk dianalisis.")
        elif outlier_percentage < 15:
            parts.append(
                f"Outlier terdeteksi pada {outlier_percentage:.1f}% baris — masih dalam batas "
                "wajar, namun perlu diperhatikan saat menafsirkan hasil PCA dan clustering."
            )
        else:
            parts.append(
                f"Outlier cukup banyak ({outlier_percentage:.1f}%) — sebaiknya ditelusuri lebih "
                "lanjut karena berpotensi menggeser hasil PCA dan clustering."
            )

        return " ".join(parts)

    def pca_narrative(self, n_components, variance_explained, n_original_features):
        total_var = variance_explained['total_variance_explained']
        pc1_ratio = variance_explained['components'][0]['variance_percentage']
        reduction_pct = (1 - n_components / n_original_features) * 100

        parts = [
            f"Dari {n_original_features} variabel asli, PCA meringkas informasi menjadi "
            f"{n_components} komponen utama yang menjelaskan {total_var:.1f}% variasi data "
            f"(reduksi dimensi sebesar {reduction_pct:.0f}%)."
        ]

        if n_components <= n_original_features * 0.3:
            parts.append(
                "Reduksi dimensi ini tergolong efektif — menandakan variabel-variabel asli "
                "saling berkorelasi cukup kuat, sehingga bisa diringkas jadi sedikit komponen."
            )
        elif n_components <= n_original_features * 0.6:
            parts.append(
                "Reduksi dimensi ini tergolong sedang — sebagian variabel saling berkorelasi, "
                "namun cukup banyak juga yang membawa informasi unik masing-masing."
            )
        else:
            parts.append(
                "Reduksi dimensi ini tergolong minim — variabel-variabel asli relatif tidak "
                "saling berkorelasi kuat, sehingga hampir semua dimensi tetap dibutuhkan untuk "
                "menjaga informasi."
            )

        parts.append(
            f"Komponen pertama (PC1) sendiri sudah menjelaskan {pc1_ratio:.1f}% variasi, "
            "menjadi sumbu pembeda paling dominan antar responden."
        )

        return " ".join(parts)

    def clustering_narrative(self, silhouette_score, k, optimal_k, cluster_sizes, total_rows):
        if silhouette_score > 0.5:
            quality = "bagus"
            quality_desc = "cluster-cluster yang terbentuk terpisah dengan jelas satu sama lain"
        elif silhouette_score > 0.3:
            quality = "cukup"
            quality_desc = "cluster-cluster yang terbentuk cukup terpisah, meski ada sedikit tumpang tindih"
        else:
            quality = "lemah"
            quality_desc = "batas antar cluster tidak terlalu tegas dan cenderung tumpang tindih"

        parts = [
            f"Model membagi data menjadi {k} cluster dengan silhouette score {silhouette_score:.3f}, "
            f"tergolong {quality} — artinya {quality_desc}."
        ]

        if k != optimal_k:
            parts.append(
                f"Perlu dicatat, jumlah cluster optimal berdasarkan silhouette score sebenarnya "
                f"k={optimal_k}, berbeda dari k={k} yang dipilih untuk analisis ini."
            )

        sizes = list(cluster_sizes.values())
        max_pct = max(sizes) / total_rows * 100
        min_pct = min(sizes) / total_rows * 100

        if max_pct - min_pct < 15:
            parts.append("Ukuran antar cluster relatif seimbang.")
        else:
            parts.append(
                f"Ukuran cluster tidak seimbang — cluster terbesar mencakup {max_pct:.1f}% "
                f"responden, sedangkan cluster terkecil hanya {min_pct:.1f}%."
            )

        return " ".join(parts)

    def profile_narrative(self, profile, overall_mean, feature_cols, top_n=3):
        diffs = {col: profile['mean_values'][col] - overall_mean[col] for col in feature_cols}
        ranked = sorted(diffs.items(), key=lambda item: -abs(item[1]))[:top_n]
        spread = float(np.std(list(diffs.values()))) if len(diffs) > 1 else 0.0

        header = f"Cluster {profile['cluster_id']} ({profile['size']} responden, {profile['percentage']:.1f}%)"

        if spread < 0.15:
            return (
                f"{header} tidak menunjukkan perbedaan mencolok dari rata-rata keseluruhan pada "
                "variabel manapun — karakteristiknya relatif mirip dengan populasi umum."
            )

        highlights = []
        for col, diff in ranked:
            direction = "lebih tinggi" if diff > 0 else "lebih rendah"
            highlights.append(f"{col} ({direction}, selisih {abs(diff):.2f})")

        return f"{header} paling dicirikan oleh nilai {', '.join(highlights)} dibanding rata-rata keseluruhan responden."

    def generate_all(self, quality_metrics, outlier_percentage, n_components, variance_explained,
                      n_original_features, silhouette_score, k, optimal_k, cluster_sizes,
                      total_rows, profiles, overall_mean, feature_cols):
        return {
            'quality': self.quality_narrative(quality_metrics, outlier_percentage),
            'pca': self.pca_narrative(n_components, variance_explained, n_original_features),
            'clustering': self.clustering_narrative(
                silhouette_score, k, optimal_k, cluster_sizes, total_rows
            ),
            'profiles': [
                self.profile_narrative(p, overall_mean, feature_cols) for p in profiles
            ]
        }
