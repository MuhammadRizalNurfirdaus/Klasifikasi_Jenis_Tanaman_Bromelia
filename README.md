# Klasifikasi Jenis Tanaman Bromelia Menggunakan Algoritma YOLOv8

> **Skripsi** — Program Studi Teknik Informatika, Fakultas Ilmu Komputer, Universitas Kuningan

## Informasi Peneliti

| | |
|---|---|
| **Nama** | Muhammad Rizal Nurfirdaus |
| **NIM** | 20230810088 |
| **Program Studi** | Teknik Informatika, Fakultas Ilmu Komputer, Universitas Kuningan |
| **Pembimbing 1** | Tito Sugiharto, S.Kom., M.Eng. |
| **Pembimbing 2** | Agus Wahyuddin, M.Kom. |

## Deskripsi

Penelitian ini membangun dan mengevaluasi model deteksi serta klasifikasi jenis tanaman hias Bromelia menggunakan **YOLOv8 (Ultralytics)** yang dilatih **dari awal (*training from scratch*)** tanpa bobot pralatih dan tanpa *transfer learning*. Data berupa citra primer yang diambil langsung di **Rumah Bunga Adenium Landscape** pada kondisi persemaian nyata (pencahayaan alami, latar belakang kompleks, tanaman tumpang tindih).

Luaran penelitian berupa model terlatih (`best.pt`), laporan evaluasi kuantitatif, serta analisis pengaruh kondisi lingkungan terhadap kinerja model.

## Fitur Utama

- **YOLOv8 Training from Scratch** — Pelatihan model dari bobot acak tanpa *pretrained weights*
- **4 Kelas Bromelia + Citra Negatif** — Model mendeteksi 4 jenis target; folder `Tidak Terdefinisi` dipakai sebagai citra negatif, bukan kelas
- **Analisis Kondisi Lingkungan** — Evaluasi pengaruh pencahayaan, latar belakang, dan tumpang tindih
- **Pipeline Lengkap** — Seluruh kode dari pembersihan data hingga inferensi dalam satu notebook (`main.ipynb`)
- **Anti Data Leakage** — Pembagian dataset berdasarkan kelompok sesi/tanaman

## Kelas Target

| ID | Nama Ilmiah (Model) | Nama Umum | Citra Mentah |
|----|---------------------|-----------|--------------|
| 0 | *Neoregelia punctatissima* | Polkadot | 822 |
| 1 | *Neoregelia johannis* | Hijau | 1.190 |
| 2 | *Vriesea carinata* | Ekor Naga | 1.619 |
| 3 | *Neoregelia carolinae* | Tricolor | 1.908 |
| – | Tidak Terdefinisi *(citra negatif, bukan kelas)* | — | 526 |
| | **Total** | | **6.065** |

Target citra asli bersih setelah pembersihan: **300–500 citra per kelas** sebelum augmentasi.

## Struktur Repositori

```
Klasifikasi_Jenis_Tanaman_Bromelia/
├── raw_dataset/                  # Data mentah target dan citra negatif
├── raw_dataset_cadangan/         # Sisa data di luar batas pemilihan (opsional)
├── dataset/                      # Dataset format YOLOv8
│   ├── images/{train,val,test}/
│   └── labels/{train,val,test}/
├── metadata.csv                  # Metadata citra (sesi, pencahayaan, dll.)
├── data.yaml                     # Konfigurasi dataset Ultralytics
├── main.ipynb                    # Seluruh kode pipeline
├── prepared_640/                 # Citra bersih 640×640 untuk Roboflow
├── annotated_export/             # Hasil ekspor Roboflow (format YOLOv8)
├── runs/                         # Keluaran pelatihan Ultralytics
├── reports/                      # Tabel, grafik, confusion matrix
├── requirements.txt
├── PRD.md
└── README.md
```

## Persyaratan Sistem

- Python 3.10+
- GPU NVIDIA (disarankan VRAM ≥ 8 GB) atau Google Colab/Kaggle
- Jupyter Notebook / JupyterLab / VS Code

## Instalasi

```bash
# 1. Clone repositori
git clone <url-repositori>
cd Klasifikasi_Jenis_Tanaman_Bromelia

# 2. Buat virtual environment (opsional, disarankan)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# 3. Install dependensi
pip install -r requirements.txt
```

## Cara Penggunaan

Seluruh pipeline dijalankan melalui notebook **`main.ipynb`** secara berurutan:

| Bagian | Isi | Catatan |
|--------|-----|---------|
| 1 | Setup dan parameter global | Atur `UNDEFINED_AS_CLASS`, `SEEDS`, `MODEL_YAML` |
| 2 | Pemindaian data mentah dan EXIF | — |
| 3 | Pembersihan data (corrupt, duplikat, blur, near-duplicate) | — |
| 4 | Pengelompokan sesi dan pembagian 70/20/10 | — |
| 5 | Pra-pemrosesan 640×640 dan `metadata.csv` | — |
| 6 | Petunjuk anotasi di Roboflow | **Langkah manual** |
| 7 | Penyusunan dataset YOLO dan `data.yaml` | — |
| 8 | Augmentasi data latih dan penyeimbangan kelas | — |
| 9 | Pelatihan from scratch dan penyetelan hiperparameter | — |
| 10 | Evaluasi pada data uji | Kunci `runs/eval/test_evaluated.json` |
| 10b | Evaluasi false positive pada citra negatif | `negative_eval_*.csv`; test hanya bila dipilih secara eksplisit |
| 10c | Pemilihan confidence threshold | Validation saja; simpan `threshold_selection.csv` |
| 11 | Analisis per kondisi lingkungan (IoU) | `11b` memakai `model.val` & `overlap_pct` |
| 12 | Analisis kesalahan | — |
| 13 | Inferensi pada citra baru | Tampilan nama latin + umum |
| 14 | Ekspor TFLite untuk Android (`export_android/`) | Aktifkan `RUN_EXPORT_TFLITE=True` |
| 14b | Tabel nama kelas (`reports/class_names.csv`) | — |

### Langkah Manual yang Diperlukan

1. **Anotasi Roboflow** — Setelah bagian 5, unggah citra dari `prepared_640/` ke Roboflow untuk anotasi *bounding box*, lalu ekspor dalam format YOLOv8 ke `annotated_export/` (tanpa augmentasi).
2. **Metadata** — Isi `plant_id`, `view`, `background`, `validated`, serta `neg_type` untuk citra negatif pada `metadata.csv`. `lighting` terisi otomatis dari waktu foto dan dapat dikoreksi; `overlap_pct` dan `overlap` dihitung dari label YOLO.

### Parameter Penting

| Parameter | Pilihan | Default |
|-----------|---------|---------|
| `UNDEFINED_AS_CLASS` | `False` (4 kelas target; nilai PRD) | `False` |
| `UNDEFINED_AS_BACKGROUND` | `True` (folder negatif tanpa label) / `False` (abaikan) | `True` |
| `BACKGROUND_MAX_RATIO` | Rasio maksimum citra negatif terhadap target | `0.10` |
| `RUN_EVAL_TEST` | Sertakan evaluasi citra negatif pada test setelah model final dipilih | `False` |
| `SEEDS` | `[42]` atau `[42, 123, 2024]` | `[42, 123, 2024]` |
| `MODEL_YAML` | `yolov8n.yaml` / `yolov8s.yaml` | `yolov8n.yaml` |
| `RUN_TUNING` | `True` / `False` | `False` |

## Konfigurasi Pelatihan

| Parameter | Nilai |
|-----------|-------|
| Arsitektur | `yolov8n.yaml` (tanpa bobot pralatih) |
| Image size | 640 |
| Epochs | 300 |
| Patience (early stopping) | 50 |
| Batch size | 16 |
| Learning rate | 0.01 |
| Seeds | `[42, 123, 2024]` |
| Deterministic | True |

Pemilihan seed dan confidence threshold menggunakan validation. Test dikunci setelah evaluasi; builder menolak menimpa `main.ipynb` yang sudah ada kecuali `--force` diminta secara eksplisit.

## Metrik Evaluasi

Model dievaluasi menggunakan metrik berikut (agregat dan per kelas):

- **Precision** — Ketepatan prediksi positif
- **Recall** — Kelengkapan deteksi
- **F1-Score** — Harmonik Precision dan Recall
- **mAP@0.5** — Mean Average Precision pada IoU 0.5
- **mAP@0.5:0.95** — Mean Average Precision pada IoU 0.5–0.95
- **Confusion Matrix** — Matriks kebingungan antar kelas

### Target Kinerja

| Metrik | Target Minimum | Target Ideal |
|--------|----------------|--------------|
| mAP@0.5 | ≥ 0,70 | ≥ 0,85 |
| mAP@0.5:0.95 | ≥ 0,50 | ≥ 0,65 |
| F1-Score per kelas | ≥ 0,65 | ≥ 0,80 |

## Lisensi

*Akan ditentukan kemudian.*

## Referensi

- Jocher, G., Chaurasia, A., & Qiu, J. (2023). *YOLO by Ultralytics* (Version 8.0.0). [GitHub](https://github.com/ultralytics/ultralytics)
- Padilla, R., et al. (2021). A comparative analysis of object detection metrics. *Electronics, 10*(3), 279.
- Terven, J., et al. (2023). A comprehensive review of YOLO architectures. *Machine Learning and Knowledge Extraction, 5*(4), 1680-1716.
- Wei, X.-S., et al. (2022). Fine-grained image analysis with deep learning: A survey. *IEEE TPAMI, 44*(12), 8927-8948.
- Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big Data, 6*(1), 60.
