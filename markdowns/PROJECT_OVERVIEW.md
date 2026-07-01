# Framework PLEx-B — Project Overview

Dokumen ini merangkum konteks project **PLEx-B** (Profiling perilaku digital calon guru
menggunakan PCA + K-Means Clustering) supaya developer baru bisa langsung paham alur kerja
tanpa harus membaca seluruh kode dari nol.

## 1. Apa yang dilakukan aplikasi ini

Aplikasi web Flask sederhana untuk:
1. Upload data survei (CSV) berisi jawaban skala Likert 1–5 dari responden (calon guru).
2. Menjalankan pipeline analisis 3 lapis: **pembersihan data → PCA → K-Means clustering**.
3. Menampilkan hasil (kualitas data, PCA, clustering, profil tiap cluster) di halaman web
   dengan grafik (matplotlib, di-encode base64) dan tabel.
4. Mengekspor hasil analisis (tanpa gambar) sebagai file JSON yang bisa di-download.

Tidak ada database — semua state hasil analisis disimpan di variabel Python
in-memory (`analysis_results` di [app.py](../app.py)), jadi hanya berlaku untuk satu proses
server / single-user session dan akan hilang saat server restart.

## 2. Struktur file

```
plex-b/
├── app.py                  # Semua route Flask (upload, analyze, results, download)
├── requirements.txt        # Flask, pandas, numpy, scikit-learn, matplotlib, seaborn, openpyxl
├── venv/                   # Virtual environment (aktifkan: source venv/bin/activate)
├── ml/
│   ├── data_prep.py        # Layer 1 — DataPreparation
│   ├── pca_analysis.py     # Layer 2 — PCAAnalysis
│   └── clustering.py       # Layer 3 — ClusteringAnalysis
├── static/
│   ├── css/custom.css
│   └── uploads/            # CSV yang diupload user disimpan di sini (termasuk sample.csv)
├── templates/
│   ├── base.html           # Layout dasar (navbar Bootstrap + Chart.js/jQuery CDN)
│   ├── index.html          # Halaman upload + konfigurasi k + trigger analisis
│   └── results.html        # Halaman hasil, 4 tab: Kualitas Data / PCA / Clustering / Profil
└── outputs/                 # Hasil export JSON (plexb_results.json)
```

## 3. Alur end-to-end (request lifecycle)

1. **`GET /`** → render `index.html`.
2. **`POST /upload`** (`app.py:30`)
   - Terima file CSV via `secure_filename`, simpan ke `static/uploads/`.
   - Deteksi kolom fitur otomatis: kolom yang namanya berawalan huruf `s`/`S` diikuti angka
     (`s1`, `s2`, ... — case-insensitive), lihat `app.py:51`.
   - Balikan JSON: jumlah baris/kolom, daftar kolom fitur, dan preview 5 baris pertama.
   - Frontend (`index.html`) menampilkan preview tabel & membuka Step 2/3.
3. **`POST /analyze`** (`app.py:68`) — jalankan pipeline 3-layer (detail di bagian 4), simpan
   hasil ke variabel global `analysis_results`.
4. **`GET /results`** → render `results.html` dari `analysis_results` (4 tab).
5. **`GET /download-results`** → tulis `outputs/plexb_results.json` (tanpa base64 plot, biar
   kecil) lalu kirim sebagai file attachment.

## 4. Pipeline ML (folder `ml/`)

### Layer 1 — `DataPreparation` ([ml/data_prep.py](../ml/data_prep.py))
- `check_data_quality`: hitung missing values, duplikat, tipe kolom, variance per kolom numerik.
- `clean_data`: drop duplicate rows, impute missing value pada kolom fitur pakai median
  (`SimpleImputer`).
- `detect_outliers`: metode **IQR** (1.5×IQR di luar Q1/Q3) per baris terhadap seluruh kolom
  fitur — dipakai hanya untuk pelaporan jumlah outlier, **tidak** membuang baris outlier dari
  data yang dipakai clustering.
- `scale_features`: **RobustScaler** (tahan outlier, cocok untuk data Likert yang bisa skewed).
- `prepare_data`: orkestrasi semua langkah di atas, return data scaled (untuk PCA) dan data
  original/clean (dipakai lagi nanti untuk profiling supaya angka rata-rata cluster mudah
  dibaca dalam skala asli 1-5, bukan hasil scaling).

### Layer 2 — `PCAAnalysis` ([ml/pca_analysis.py](../ml/pca_analysis.py))
- Jika `n_components` tidak diberikan (kondisi default di app.py): fit PCA penuh dulu, cari
  jumlah komponen minimum yang menjelaskan **≥80% cumulative variance**, baru fit ulang PCA
  dengan jumlah komponen itu.
- Hasilkan info variance per komponen, plus dua chart matplotlib (scree plot & cumulative
  variance plot) yang di-encode ke base64 supaya bisa langsung disisipkan sebagai `<img
  src="data:image/png;base64,...">` di template.

### Layer 3 — `ClusteringAnalysis` ([ml/clustering.py](../ml/clustering.py))
- `determine_optimal_k`: loop k = 2..10, jalankan `KMeans` (random_state=42, n_init=10) untuk
  tiap k, hitung inertia (elbow) & silhouette score. **k optimal dipilih dari silhouette
  score tertinggi**, bukan dari elbow secara visual.
- `run_clustering`: jalankan KMeans final dengan k yang dipilih user (default k=4 dari slider
  di `index.html`), hasilkan label, cluster centers, silhouette score, ukuran tiap cluster.
- `create_elbow_plot` / `create_cluster_scatter`: chart matplotlib (base64) — scatter plot
  memakai 2 komponen PCA pertama (PC1 vs PC2) untuk visualisasi 2D.
- `profile_clusters`: untuk tiap cluster, hitung mean & std tiap kolom fitur **dari data
  original/clean** (skala Likert asli, bukan hasil scaling) — ini yang ditampilkan di tab
  "Profil Cluster".

## 5. Format data input yang diharapkan

- File CSV, kolom fitur wajib bernama `S1, S2, ..., S36` (atau lowercase `s1, s2, ...`) berisi
  skala Likert 1–5. Kolom lain (demografi dsb) bebas, diabaikan oleh pipeline analisis.
- Contoh nyata ada di [static/uploads/sample.csv](../static/uploads/sample.csv) — header berisi
  36 kolom fitur `s1`..`s36` plus kolom demografi (Year of study, Gender, Living Place, dst).
- Kalau tidak ada kolom yang match pattern `s<angka>`, endpoint `/analyze` return error 400.

## 6. Menjalankan project

```bash
cd /Applications/XAMPP/xamppfiles/htdocs/flask/plex-b
source venv/bin/activate
python3 app.py        # jalan di http://0.0.0.0:5000, debug=True
```

## 7. Hal-hal penting / gotcha untuk developer baru

- **State tidak persisten**: `analysis_results` adalah variabel global in-memory, bukan
  session per-user dan bukan tersimpan ke disk kecuali user klik "Download JSON". Kalau ada
  multi-user, satu user bisa menimpa hasil user lain — cocok untuk demo/single-user, belum
  production-ready untuk banyak concurrent user.
- **k optimal vs k yang dipakai**: sistem menghitung `optimal_k` (dari silhouette score)
  hanya sebagai rekomendasi yang ditampilkan di UI; clustering final tetap pakai `k` yang
  dipilih user lewat slider (default 4).
- **Outlier tidak di-drop**: outlier dihitung/dilaporkan tapi baris outlier tetap ikut dalam
  scaling, PCA, dan clustering — perlu diperhatikan kalau ke depan ingin menambahkan opsi
  exclude outlier.
- **Random state di-fix** (`random_state=42`) di semua `KMeans` call → hasil clustering
  reproducible antar run untuk data yang sama.
- **Secret key hardcoded** (`app.secret_key = 'plexb-secret-key-2024'` di `app.py:12`) —
  perlu dipindah ke environment variable sebelum deploy ke production.
- **Upload folder tidak dibersihkan**: setiap file yang diupload akan menumpuk permanen di
  `static/uploads/` (kecuali nama file sama, akan overwrite karena `secure_filename`).

## 8. Potensi pengembangan lanjutan

- Tambahkan opsi exclude outlier sebelum clustering.
- Persisten-kan `analysis_results` per session (pakai Flask `session` yang sudah di-import
  tapi belum dipakai) atau simpan ke DB, supaya multi-user aman.
- Validasi jumlah kolom fitur (harus 36) dan range nilai (1–5) saat upload.
- Pindahkan secret key & config lain ke `.env` / environment variables.
