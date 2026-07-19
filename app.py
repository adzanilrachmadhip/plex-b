import json
import logging
import os

import pandas as pd
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename

from ml.clustering import ClusteringAnalysis
from ml.data_prep import DataPreparation
from ml.narrative import NarrativeGenerator
from ml.pca_analysis import PCAAnalysis

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger('plexb')

app = Flask(__name__)
app.secret_key = 'plexb-secret-key-2024'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
app.config['ALLOWED_EXTENSIONS'] = {'csv'}


CORS(app, resources={r"/*": {"origins": "*"}})


analysis_results = {}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def success_response(data=None, message="Success", status_code=200):
    return jsonify({
        'success': True,
        'data': data,
        'error': None,
        'message': message
    }), status_code


def error_response(message, status_code=400, error=None):
    return jsonify({
        'success': False,
        'data': None,
        'error': error or message,
        'message': message
    }), status_code


def strip_plots(results):
    """Salinan hasil analisis tanpa gambar base64, biar response JSON ringkas."""
    api_data = {k: v for k, v in results.items() if k not in ('pca', 'clustering')}
    api_data['pca'] = {k: v for k, v in results['pca'].items()
                        if k not in ('scree_plot', 'cumvar_plot')}
    api_data['clustering'] = {k: v for k, v in results['clustering'].items()
                               if k not in ('elbow_plot', 'cluster_scatter')}
    return api_data


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'service': 'plexb-api'}), 200


@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return error_response('Tidak ada file yang diberikan', 400)

        file = request.files['file']

        if file.filename == '':
            return error_response('Tidak ada file yang dipilih', 400)

        if not allowed_file(file.filename):
            return error_response('Tipe file tidak valid. Hanya CSV yang diizinkan', 400)

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        logger.info(f"POST /upload - file={filename}")

        df = pd.read_csv(filepath)

        # Deteksi kolom fitur (case-insensitive: s1/S1)
        feature_cols = [col for col in df.columns if col.lower().startswith('s') and col[1:].isdigit()]

        return success_response(
            data={
                'filename': filename,
                'filepath': filepath,
                'rows': len(df),
                'columns': len(df.columns),
                'column_names': df.columns.tolist(),
                'feature_cols': feature_cols,
                'preview': df.head(5).fillna('').to_dict(orient='records')
            },
            message='File berhasil diupload'
        )

    except Exception as e:
        logger.exception("Error di /upload")
        return error_response('Gagal memproses file upload', 500, error=str(e))


@app.route('/analyze', methods=['POST'])
def analyze():
    global analysis_results

    try:
        data = request.get_json(silent=True) or {}
        filepath = data.get('filepath')
        k_clusters = int(data.get('k', 4))

        if not filepath or not os.path.exists(filepath):
            return error_response('File tidak ditemukan', 400)

        logger.info(f"POST /analyze - filepath={filepath} k={k_clusters}")

        df = pd.read_csv(filepath)
        feature_cols = [col for col in df.columns if col.lower().startswith('s') and col[1:].isdigit()]

        if len(feature_cols) == 0:
            return error_response(
                'Tidak ada kolom fitur ditemukan (diharapkan kolom dengan prefix s/S, misal s1, s2, ... atau S1, S2, ...)',
                400
            )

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

        return success_response(
            data=strip_plots(analysis_results),
            message='Analisis berhasil dijalankan'
        )

    except Exception as e:
        logger.exception("Error di /analyze")
        return error_response('Gagal menjalankan analisis', 500, error=str(e))


@app.route('/results')
def results():
    return render_template('results.html', results=analysis_results)


@app.route('/download-results')
def download_results():
    if not analysis_results:
        return error_response('Belum ada hasil analisis', 400)

    output_path = os.path.join('outputs', 'plexb_results.json')

    with open(output_path, 'w') as f:
        json.dump(strip_plots(analysis_results), f, indent=2)

    return send_file(output_path, as_attachment=True)


@app.errorhandler(400)
def handle_400(e):
    message = getattr(e, 'description', 'Permintaan tidak valid')
    return error_response(message, 400)


@app.errorhandler(404)
def handle_404(e):
    return error_response('Endpoint tidak ditemukan', 404)


@app.errorhandler(500)
def handle_500(e):
    logger.exception("Unhandled 500 error")
    return error_response('Terjadi kesalahan pada server', 500)


if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs('outputs', exist_ok=True)

    HOST = os.environ.get('HOST', '0.0.0.0')
    PORT = int(os.environ.get('PORT', 5000))
    FLASK_DEBUG = os.environ.get('FLASK_DEBUG', 'True').lower() in ('1', 'true', 'yes')

    logger.info(f"Starting PLEx-B API on {HOST}:{PORT} (debug={FLASK_DEBUG})")
    app.run(debug=FLASK_DEBUG, host=HOST, port=PORT)
