from flask import Flask, render_template, request, jsonify, send_file, session
import os
import pandas as pd
import json
from werkzeug.utils import secure_filename

from ml.data_prep import DataPreparation
from ml.pca_analysis import PCAAnalysis
from ml.clustering import ClusteringAnalysis
from ml.narrative import NarrativeGenerator

app = Flask(__name__)
app.secret_key = 'plexb-secret-key-2024'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
app.config['ALLOWED_EXTENSIONS'] = {'csv'}

# Simpan hasil analisis di memory (untuk session tunggal)
analysis_results = {}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'Tidak ada file yang diberikan'}), 400

        file = request.files['file']

        if file.filename == '':
            return jsonify({'error': 'Tidak ada file yang dipilih'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': 'Tipe file tidak valid. Hanya CSV yang diizinkan'}), 400

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        df = pd.read_csv(filepath)

        # Deteksi kolom fitur (case-insensitive: s1/S1)
        feature_cols = [col for col in df.columns if col.lower().startswith('s') and col[1:].isdigit()]

        return jsonify({
            'success': True,
            'filename': filename,
            'filepath': filepath,
            'rows': len(df),
            'columns': len(df.columns),
            'column_names': df.columns.tolist(),
            'feature_cols': feature_cols,
            'preview': df.head(5).fillna('').to_dict(orient='records')
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/analyze', methods=['POST'])
def analyze():
    global analysis_results

    try:
        data = request.json
        filepath = data.get('filepath')
        k_clusters = int(data.get('k', 4))

        if not filepath or not os.path.exists(filepath):
            return jsonify({'error': 'File tidak ditemukan'}), 400

        df = pd.read_csv(filepath)
        feature_cols = [col for col in df.columns if col.lower().startswith('s') and col[1:].isdigit()]

        if len(feature_cols) == 0:
            return jsonify({'error': 'Tidak ada kolom fitur ditemukan (diharapkan kolom dengan prefix s/S, misal s1, s2, ... atau S1, S2, ...)'}), 400

        # Layer 1: Persiapan Data
        data_prep = DataPreparation()
        prep_results = data_prep.prepare_data(filepath, feature_cols)

        # Layer 2: PCA
        pca_analyzer = PCAAnalysis()
        X_scaled = prep_results['data'][feature_cols].values
        pca_results = pca_analyzer.run_pca(X_scaled)
        variance_info = pca_analyzer.get_variance_explained()
        scree_plot = pca_analyzer.create_scree_plot()
        cumvar_plot = pca_analyzer.create_cumulative_variance_plot()

        # Layer 3: Clustering
        clustering = ClusteringAnalysis()
        X_pca = pca_results['transformed_data']

        optimal_k_data = clustering.determine_optimal_k(X_pca)
        elbow_plot = clustering.create_elbow_plot(optimal_k_data)

        cluster_results = clustering.run_clustering(X_pca, k_clusters)
        cluster_scatter = clustering.create_cluster_scatter(X_pca, cluster_results['labels'])

        profiles = clustering.profile_clusters(
            prep_results['original_data'],
            cluster_results['labels'],
            feature_cols
        )

        outlier_percentage = float(prep_results['outlier_count'] / prep_results['total_rows'] * 100)
        overall_mean = prep_results['original_data'][feature_cols].mean()

        narrative_gen = NarrativeGenerator()
        narrative = narrative_gen.generate_all(
            quality_metrics=prep_results['quality_metrics'],
            outlier_percentage=outlier_percentage,
            n_components=pca_results['n_components'],
            variance_explained=variance_info,
            n_original_features=len(feature_cols),
            silhouette_score=cluster_results['silhouette_score'],
            k=k_clusters,
            optimal_k=optimal_k_data['optimal_k'],
            cluster_sizes=cluster_results['cluster_sizes'],
            total_rows=prep_results['total_rows'],
            profiles=profiles,
            overall_mean=overall_mean,
            feature_cols=feature_cols
        )

        analysis_results = {
            'data_quality': prep_results['quality_metrics'],
            'outliers': {
                'count': prep_results['outlier_count'],
                'percentage': outlier_percentage
            },
            'pca': {
                'n_components': pca_results['n_components'],
                'variance_explained': variance_info,
                'scree_plot': scree_plot,
                'cumvar_plot': cumvar_plot
            },
            'clustering': {
                'k': k_clusters,
                'silhouette_score': cluster_results['silhouette_score'],
                'cluster_sizes': cluster_results['cluster_sizes'],
                'optimal_k': optimal_k_data['optimal_k'],
                'elbow_plot': elbow_plot,
                'cluster_scatter': cluster_scatter
            },
            'profiles': profiles,
            'narrative': narrative
        }

        return jsonify({'success': True})

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/results')
def results():
    return render_template('results.html', results=analysis_results)


@app.route('/download-results')
def download_results():
    if not analysis_results:
        return jsonify({'error': 'Belum ada hasil analisis'}), 400

    output_path = os.path.join('outputs', 'plexb_results.json')

    # Buat salinan tanpa plot base64 agar file JSON lebih kecil
    export_data = {k: v for k, v in analysis_results.items() if k != 'pca' and k != 'clustering'}
    export_data['pca'] = {k: v for k, v in analysis_results['pca'].items()
                          if k not in ('scree_plot', 'cumvar_plot')}
    export_data['clustering'] = {k: v for k, v in analysis_results['clustering'].items()
                                  if k not in ('elbow_plot', 'cluster_scatter')}

    with open(output_path, 'w') as f:
        json.dump(export_data, f, indent=2)

    return send_file(output_path, as_attachment=True)


if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs('outputs', exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5000)
