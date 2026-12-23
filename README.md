# Submission 2: Credit Risk Prediction End-to-End MLOps System

Nama: Faishal Anwar Hasyim

Username dicoding: anwarfaishal86

| | Deskripsi |
| ----------- | ----------- |
| Dataset | [Credit Risk Dataset (Kaggle)](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) — 32.581 catatan historis peminjam (32.409 sampel bersih & unik setelah deduplikasi, penghapusan anomali usia/masa kerja ekstrem, dan imputasi nilai kosong berbasis domain) dengan 11 fitur demografis, finansial, dan riwayat kredit (`person_age`, `person_income`, `person_home_ownership`, `person_emp_length`, `loan_intent`, `loan_grade`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, `cb_person_default_on_file`, `cb_person_cred_hist_length`) serta target klasifikasi biner `loan_status` (`0` = Lancar / *Non-Default* 78,13%, `1` = Gagal Bayar / *Default* 21,87%). |
| Masalah | Lembaga keuangan dan *fintech lending* menghadapi risiko kredit macet (*loan default*) yang berdampak langsung pada kerugian portofolio dan pencadangan modal. Penilaian kelayakan kredit manual bersifat lambat dan tidak konsisten, sementara model machine learning yang tidak terintegrasi dalam pipeline MLOps rentan mengalami *training-serving skew*, regresi performa tanpa deteksi, serta minim visibilitas saat melayani permintaan prediksi secara *real-time* di lingkungan cloud. |
| Solusi machine learning | Membangun sistem *end-to-end Machine Learning Operations (MLOps)* berbasis **TensorFlow Extended (TFX)** dengan pipeline orchestrator **Apache Beam (`BeamDagRunner`)** yang disimpan pada direktori `anwarfaishal86-pipeline/`. Seluruh 10 komponen pipeline (`CsvExampleGen`, `StatisticsGen`, `SchemaGen`, `ExampleValidator`, `Transform`, `Tuner`, `Trainer`, `Resolver`, `Evaluator`, `Pusher`) ditulis secara modular mengikuti prinsip *clean code* di direktori `modules/` (skor `pylint` **10.00/10**). Model tervalidasi dideploy menggunakan **Docker + TensorFlow Serving** ke komputasi cloud **Render**, diuji langsung via notebook `anwarfaishal86-testing.ipynb`, dan dipantau secara kontinu melalui **Prometheus** yang tersinkronisasi dengan dashboard **Grafana**. Target performa ditetapkan pada **BinaryAccuracy ≥ 0,85** dan **AUC ≥ 0,85**. |
| Metode pengolahan | 1. **EDA & Data Cleaning**: Menghapus 165 baris duplikat identik (mencegah *data leakage* antar split), membuang 7 anomali ekstrem tidak realistis (`person_age > 100` dan `person_emp_length > 60`), serta melakukan imputasi domain (`loan_int_rate` dengan median per `loan_grade`, `person_emp_length` dengan median populasi) sehingga tersisa 32.409 sampel bersih dengan 0 *missing values*.<br>2. **Data Splitting**: Pembagian deterministik 80% `train` (8 *hash buckets*) dan 20% `eval` (2 *hash buckets*) oleh `CsvExampleGen`.<br>3. **TensorFlow Transform (`modules/transform.py`)**: 4 fitur kategorikal (`person_home_ownership`, `loan_intent`, `loan_grade`, `cb_person_default_on_file`) diindeks dengan `tft.compute_and_apply_vocabulary` (+1 *OOV bucket*) lalu di-*one-hot encode*; 2 fitur moneter berdistribusi *right-skewed* (`person_income`, `loan_amnt`) ditransformasi dengan `tf.math.log1p` sebelum `tft.scale_to_z_score`; 5 fitur numerik kontinu lainnya distandardisasi dengan `tft.scale_to_z_score`. Seluruh graf TFT ditanamkan ke signature `serving_default` pada `SavedModel` untuk menjamin *zero training-serving skew*. |
| Arsitektur model | **Wide & Deep Tabular Neural Network** (Keras Functional API di `modules/model_utils.py`) yang menggabungkan jalur *wide* (koneksi langsung dari 30 dimensi fitur hasil transformasi) dengan jalur *deep* berupa blok bertingkat `Dense(ReLU) → BatchNormalization → Dropout` sebelum lapisan fusi dan output `Dense(1, activation='sigmoid')`. Konfigurasi optimal diperoleh otomatis oleh komponen **TFX Tuner** (`KerasTuner RandomSearch`, 8 *trials*, objektif `val_auc` *maximize*, skor terbaik `0,9253` pada Trial 5): **`num_layers = 4`**, **`dense_units = 96`**, **`dropout_rate = 0.2`**, dan **`learning_rate = 0.003`** (optimizer `Adam`, loss `binary_crossentropy`, callbacks `TensorBoard`, `EarlyStopping`, dan `ReduceLROnPlateau`). |
| Metrik evaluasi | Evaluasi otomatis dijalankan oleh **TensorFlow Model Analysis (`Evaluator`)** pada keseluruhan populasi (**Overall**) dan segmen risiko (*fairness slicing* berdasarkan `loan_grade`, `person_home_ownership`, dan `cb_person_default_on_file`) menggunakan **BinaryAccuracy**, **AUC (Area Under ROC Curve)**, **Precision**, **Recall**, serta komponen *confusion matrix* (`TP`, `FP`, `TN`, `FN`, `ExampleCount`). Model dibandingkan terhadap baseline (`LatestBlessedModelStrategy` via `Resolver`) dengan gerbang *blessing* ketat (`BinaryAccuracy ≥ 0,85` dan `AUC ≥ 0,85`). |
| Performa model | Model lolos validasi kualitas otomatis (**Status: `BLESSED`**) pada 6.504 data evaluasi TFMA dengan hasil:<br>• **Overall**: **BinaryAccuracy = 92,96%**, **AUC = 0,9262**, **Precision = 96,17%**, **Recall = 70,63%** (`TP=1.005`, `FP=40`, `TN=5.041`, `FN=418`).<br>• **Fairness Slicing Utama**: `cb_person_default_on_file=N` (Acc **93,61%**, AUC **0,9235**), `cb_person_default_on_file=Y` (Acc **89,98%**, AUC **0,9150**), `person_home_ownership=OWN` (Acc **98,13%**, AUC **0,9940**), `person_home_ownership=RENT` (Acc **92,69%**, AUC **0,9372**), `person_home_ownership=MORTGAGE` (Acc **92,22%**, AUC **0,8515**), `loan_grade=A` (Acc **95,51%**, AUC **0,9118**), `loan_grade=D` (Acc **92,92%**, AUC **0,9693**).<br>• **Cloud REST API Testing**: Berhasil melayani *single*, *batch* (30 sampel), dan 25 *sequential requests* dengan **100% `HTTP 200 OK`** serta latensi median *end-to-end* **378,06 ms** (latensi inferensi internal server ~1–3 ms). |
| Opsi deployment | Model diekspor oleh `Pusher` ke `serving_model_dir/1797980009` dan dikemas dalam **Docker container** berbasis `tensorflow/serving:2.15.1` (`Dockerfile`) dengan dukungan `$PORT` dinamis (`--rest_api_port=${PORT:-8501}`) dan flag `--monitoring_config_file=/monitoring/prometheus.config`. Container di-deploy ke **Render Cloud** (Web Service Docker, terhubung langsung dengan repositori GitHub `Faishal-Anwar/credit-risk-mlops-tfx`) dengan pemakaian memori ringan (~58 MiB RAM) dan endpoint HTTPS publik aktif. |
| Web app | [credit-risk-model](https://credit-risk-mlops-tfx.onrender.com/v1/models/credit-risk-model/metadata) |
| Monitoring | Sistem pemantauan dijalankan menggunakan **Prometheus** (`monitoring/Dockerfile`, `monitoring/prometheus.yml`, `monitoring/prometheus.config`) yang melakukan *scraping* HTTPS setiap 5 detik ke endpoint cloud `https://credit-risk-mlops-tfx.onrender.com/monitoring/prometheus/metrics` dan disinkronisasi ke dashboard **Grafana** (8 panel: *Endpoint Status*, *Total Prediction Requests*, *Total TF Graph Runs*, *SavedModel Load Latency*, *Request Rate*, *Inference Latency p95 & Avg*, *Cumulative Requests*, dan *HTTPS Scrape Duration*). Hasil pemantauan menunjukkan status target **`UP (ONLINE)`**, **34 total prediction requests (`status="OK"`)** dengan 0 error, **31 eksekusi graf TensorFlow**, waktu muat *SavedModel* **2,3 detik**, laju permintaan puncak **0,55 req/s**, serta latensi inferensi internal server rata-rata **~1 ms** (p95 **~3 ms**). |

---

## Arsitektur End-to-End MLOps Pipeline

```mermaid
flowchart LR
    A[Raw Credit Risk CSV<br/>32,581 rows] --> B[EDA & Domain Cleaning<br/>32,409 unique rows]
    B --> C[CsvExampleGen<br/>80% Train / 20% Eval]
    C --> D[StatisticsGen]
    D --> E[SchemaGen]
    E --> F[ExampleValidator<br/>0 Anomalies]
    C --> G[Transform<br/>Embedded TFT Graph]
    E --> G
    G --> H[Tuner<br/>KerasTuner RandomSearch]
    G --> I[Trainer<br/>Wide & Deep Tabular NN]
    H --> I
    I --> J[Evaluator<br/>TFMA + Fairness Slicing]
    K[Resolver<br/>LatestBlessedModel] --> J
    J -->|BLESSED| L[Pusher<br/>serving_model_dir/1797980009]
    L --> M[Docker TensorFlow Serving<br/>Render Cloud HTTPS]
    M --> N[anwarfaishal86-testing.ipynb<br/>REST API Verification]
    M --> O[Prometheus<br/>HTTPS Metrics Scraping]
    O --> P[Grafana Dashboard<br/>8 Real-Time Panels]
```

---

## Pemenuhan Kriteria Wajib & Seluruh Saran Bintang 5

| Kategori | Implementasi | Bukti / Berkas |
| --- | --- | --- |
| **Kriteria 1: TFX Pipeline + Apache Beam** | Seluruh 10 komponen dijalankan dengan `BeamDagRunner` | `anwarfaishal86-pipeline/`, `local_pipeline.py`, `credit_risk_pipeline.ipynb` |
| **Kriteria 2: Dokumentasi Proyek** | Penjelasan markdown tiap tahap di notebook + dokumentasi lengkap Markdown | `credit_risk_pipeline.ipynb`, `README.md` |
| **Kriteria 3: Cloud Deployment** | Docker TensorFlow Serving aktif di Render Cloud (HTTPS publik) | `Dockerfile`, `serving_model_dir/`, `anwarfaishal86-deployment.png` |
| **Kriteria 4: Monitoring Prometheus** | Prometheus aktif men-scrape endpoint cloud Render over HTTPS | `monitoring/Dockerfile`, `monitoring/prometheus.config`, `monitoring/prometheus.yml`, `anwarfaishal86-monitoring.png` |
| **Saran 1: Komponen Tuner** | `TFX Tuner` (`KerasTuner RandomSearch`, 8 trials, `val_auc`) | `modules/tuner.py`, `anwarfaishal86-pipeline/Tuner/` |
| **Saran 2: Clean Code + Pylint** | Modul terstruktur (DRY, SRP, type hints, docstrings) skor **10.00/10** | `modules/`, `.pylintrc`, `anwarfaishal86-pylint.png` |
| **Saran 3: Cloud Testing Notebook** | Pengujian status, metadata, *single*, *batch*, dan *load* ke Render Cloud | `anwarfaishal86-testing.ipynb` |
| **Saran 4: Grafana + Prometheus** | Sinkronisasi Grafana dengan Prometheus (8 panel real-time) | `anwarfaishal86-grafana-dashboard.png`, `monitoring/grafana_dashboard.json` |

---

## Hasil Evaluasi Model & Fairness Slicing (`TFMA Evaluator`)

![TFMA Evaluation Metrics](assets/tfma_evaluation_metrics.png)

| Slice | Example Count | Binary Accuracy | AUC | Precision | Recall | TP | FP | TN | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | **6.504** | **0,9296** | **0,9262** | **0,9617** | **0,7063** | **1.005** | **40** | **5.041** | **418** |
| `cb_person_default_on_file=N` | 5.336 | 0,9361 | 0,9235 | 0,9654 | 0,6788 | 670 | 24 | 4.325 | 317 |
| `cb_person_default_on_file=Y` | 1.168 | 0,8998 | 0,9150 | 0,9544 | 0,7683 | 335 | 16 | 716 | 101 |
| `person_home_ownership=OWN` | 535 | 0,9813 | 0,9940 | 0,8571 | 0,9000 | 36 | 6 | 489 | 4 |
| `person_home_ownership=RENT` | 3.228 | 0,9269 | 0,9372 | 0,9686 | 0,7994 | 833 | 27 | 2.159 | 209 |
| `person_home_ownership=MORTGAGE` | 2.725 | 0,9222 | 0,8515 | 0,9481 | 0,3844 | 128 | 7 | 2.385 | 205 |
| `person_home_ownership=OTHER` | 16 | 1,0000 | 1,0000 | 1,0000 | 1,0000 | 8 | 0 | 8 | 0 |
| `loan_grade=A` | 2.136 | 0,9551 | 0,9118 | 0,9394 | 0,5849 | 124 | 8 | 1.916 | 88 |
| `loan_grade=B` | 2.098 | 0,9361 | 0,8963 | 0,9640 | 0,6294 | 214 | 8 | 1.750 | 126 |
| `loan_grade=C` | 1.291 | 0,8869 | 0,8198 | 0,9667 | 0,5070 | 145 | 5 | 1.000 | 141 |
| `loan_grade=D` | 734 | 0,9292 | 0,9693 | 0,9749 | 0,9023 | 388 | 10 | 294 | 42 |
| `loan_grade=E` | 180 | 0,9000 | 0,9349 | 0,9688 | 0,8611 | 93 | 3 | 69 | 15 |
| `loan_grade=F` | 47 | 0,7660 | 0,9078 | 0,8276 | 0,8000 | 24 | 5 | 12 | 6 |
| `loan_grade=G` | 18 | 0,9444 | 0,9412 | 0,9444 | 1,0000 | 17 | 1 | 0 | 0 |

---

## Bukti Kualitas Kode, Cloud Deployment & Monitoring

### 1. Penilaian Clean Code (`pylint modules/`) — Skor 10.00/10
![Pylint 10/10](anwarfaishal86-pylint.png)

### 2. Cloud Deployment TensorFlow Serving (Render)
- **Model Metadata**: https://credit-risk-mlops-tfx.onrender.com/v1/models/credit-risk-model/metadata
- **Model Status**: https://credit-risk-mlops-tfx.onrender.com/v1/models/credit-risk-model
- **Predict API**: `POST https://credit-risk-mlops-tfx.onrender.com/v1/models/credit-risk-model:predict`
- **Prometheus Metrics**: https://credit-risk-mlops-tfx.onrender.com/monitoring/prometheus/metrics

![Cloud Deployment Metadata](anwarfaishal86-deployment.png)

### 3. Monitoring Prometheus (Scraping Live Render Cloud)
![Prometheus Monitoring](anwarfaishal86-monitoring.png)

### 4. Dashboard Monitoring Grafana (Tersinkronisasi dengan Prometheus)
![Grafana Dashboard](anwarfaishal86-grafana-dashboard.png)

---

## Cara Menjalankan Proyek Secara Lokal

### 1. Menjalankan TFX Pipeline (Apache Beam)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python local_pipeline.py
```

### 2. Pemeriksaan Clean Code dengan Pylint
```bash
pylint modules/
```

### 3. Menjalankan TensorFlow Serving & Monitoring (Prometheus + Grafana)
```bash
# Build & jalankan TensorFlow Serving
docker build -t credit-risk-serving .
docker run -d --name credit-risk-serving -p 8501:8501 credit-risk-serving

# Build & jalankan Prometheus (scraping endpoint cloud Render)
docker network create credit-risk-mon-net
docker build -t credit-risk-prometheus ./monitoring
docker run -d --name credit-risk-prometheus --network credit-risk-mon-net -p 9091:9090 credit-risk-prometheus

# Jalankan Grafana dan hubungkan datasource ke http://credit-risk-prometheus:9090
docker run -d --name credit-risk-grafana --network credit-risk-mon-net -p 3001:3000 grafana/grafana:latest
```
