# PRD: Deteksi dan Klasifikasi Jenis Tanaman Bromelia Menggunakan YOLOv8

| Item | Keterangan |
|------|------------|
| **Judul Skripsi** | Deteksi dan Klasifikasi Jenis Tanaman Bromelia Menggunakan Algoritma You Only Look Once (YOLOv8) *(judul yang disetujui/ACC; sesuai catatan KTA 2)* |
| **Peneliti** | Muhammad Rizal Nurfirdaus (NIM 20230810088) |
| **Program Studi** | Teknik Informatika, Fakultas Ilmu Komputer, Universitas Kuningan |
| **Rumpun Keilmuan** | Computer Vision |
| **Studi Kasus** | Rumah Bunga Adenium Landscape |
| **Calon Pembimbing** | 1) Tito Sugiharto, S.Kom., M.Eng. 2) Agus Wahyuddin, M.Kom. |
| **Versi Dokumen** | 2.2 FINAL (29 November 2026): satu berkas `PRD.md` yang memuat seluruh pembahasan, spesifikasi, alur program, langkah pembuatan, **dan kode lengkap `main.ipynb` (Lampiran B)** |
| **Status** | Draft untuk dikonsultasikan ke pembimbing |

---

## Daftar Isi

> **Cara mendapatkan `main.ipynb`:** notebook tidak dikirim sebagai berkas terpisah. Seluruh kodenya ada di **Lampiran B** dokumen ini; jalankan skrip **Lampiran C** (`python build_notebook.py PRD.md main.ipynb`) atau minta agent Antigravity memakai Prompt Fase 0 (bagian 20.3).

| Bagian | Isi |
|---|---|
| 0 | Riwayat revisi dan sinkronisasi dengan notebook |
| 1-5 | Ringkasan, latar belakang, tujuan, ruang lingkup, kelas target, penamaan kelas (nama latin + nama umum), dan jumlah data |
| 6-7 | Persyaratan fungsional dan persyaratan data (cara memotret, pembersihan, pembagian, skala tumpang tindih, validasi ahli) |
| 8-9 | Spesifikasi model, pelatihan, dan evaluasi |
| 10-12 | Struktur repositori, isi notebook, pipeline, dan lingkungan teknis |
| 13-17 | Risiko, sinkronisasi proposal, jadwal, Definition of Done, pustaka |
| **18** | **Ringkasan semua pembahasan dan keputusan kita** |
| **19** | **Alur program dan langkah-langkah pembuatan dari awal sampai akhir** |
| **20** | **Panduan coding dengan Antigravity (aturan agent dan prompt siap tempel)** |
| **Lampiran B** | **Kode lengkap `main.ipynb`, sel demi sel (sumber tunggal notebook)** |
| **Lampiran C** | **Skrip `build_notebook.py` untuk membuat `main.ipynb` dari Lampiran B** |

---

## 0. Riwayat dan Catatan Revisi

### 0.1 Riwayat Versi

| Versi | Tanggal | Isi |
|-------|---------|-----|
| 1.0 | 16 November 2026 | PRD awal: 5 folder data (4.064 citra mentah), pelatihan YOLOv8 dari awal, analisis per kondisi lingkungan, tanpa aplikasi. |
| 1.1 | 26 November 2026 | Revisi sesuai Lembar Catatan KTA (25 November 2026): judul "Deteksi dan Klasifikasi", pembagian sebelum augmentasi, jumlah citra 300-500/kelas, skala tumpang tindih, validasi ahli; ditambah komposisi latar dan prototipe Android bersyarat [D3]. |
| 1.2 | 28 November 2026 | Judul final disetujui: Deteksi dan Klasifikasi Jenis Tanaman Bromelia Menggunakan Algoritma You Only Look Once (YOLOv8); Pembaruan dataset terbaru (6.065 citra mentah, folder *Polkadot* dan *Hijau*, folder *Fireball* dan *punctatissima* tidak ada lagi); tabel kelas, 5.1, `data.yaml`, risiko, dan bagian 14 disesuaikan; keputusan baru D4 (nama dan pemetaan kelas). |
| 1.3 | 28 November 2026 | Sinkronisasi dengan `main.ipynb` v1.3: sel tambahan (1.3b, 3.5, 4.1, 7.1, 7.3, 7.4, 9.3, 11b, 14), seed dipilih dari validation set, evaluasi per kondisi dengan IoU, pemetaan ulang class ID Roboflow, grup video anti-leakage; struktur dan keputusan lama notebook tidak diubah. |
| 2.1 | 28 November 2026 | Keputusan D4 selesai: nama kelas memakai nama latin (*Neoregelia punctatissima* = Polkadot, *Neoregelia johannis* = Hijau, *Vriesea carinata* = Ekor Naga, *Neoregelia carolinae* = Tricolor) dengan nama pedagang/botani sebagai keterangan; `COMMON_NAMES`, `DISPLAY_NAMES`, `labels_display.txt`, `species_info.json` ditambahkan; Fireball tidak lagi menjadi kelas (ID 1 = *N. johannis*). |

### 0.2 Sinkronisasi dengan `main.ipynb` v1.3

`main.ipynb` dibangun dari **Lampiran B** dokumen ini (48 sel). Isinya adalah notebook riset awal peneliti ditambah perbaikan v1.3 dan v1.4. Tabel berikut hanya riwayat perubahan terhadap notebook awal. Yang dipertahankan dari notebook awal: pelatihan *from scratch*, 5 kelas (`nc=5`), augmentasi offline setelah pembagian, alur Roboflow (`prepared_640` ke `annotated_export`), `data.yaml` relatif, parameter lama, dan blok Colab.

| Sel | Perubahan | Mengembalikan perilaku lama |
|-----|-----------|-----------------------------|
| 1.3 | `CLASS_ALIASES` dan peringatan folder yang tidak terpetakan | biarkan `{}` |
| 1.3 (v1.4) | `CLASS_DEFINITIONS` memakai nama latin (ID 1 = *N. johannis*), `COMMON_NAMES`, `DISPLAY_NAMES`, tampilan nama ganda pada inferensi; sel 7.1 mengenali nama umum | `SHOW_COMMON_NAME=False` = tampilan hanya nama latin |
| 1.3b (baru) | Parameter tambahan dan fungsi pemetaan nama berkas Roboflow, skala tumpang tindih | n/a |
| 3.3 | `BLUR_NORMALIZE_SIDE` (skor blur dinormalisasi resolusi) | `None` |
| 3.5 (baru) | Filter kecerahan/ukuran dan `select_subset` (maks 500/kelas, beragam lintas sesi) | `RUN_EXTRA_FILTERS=False`, `RUN_SELECTION=False` |
| 4 | Jendela sesi `SESSION_WINDOW_MINUTES`; satu video satu kelompok (kode lama memecah satu video menjadi batch 15 frame sehingga bisa tersebar ke beberapa subset) | `SESSION_WINDOW_MINUTES=1`, `VIDEO_FRAMES_PER_GROUP=15` |
| 4.1 (baru) | Verifikasi anti-leakage (sesi dan video), kecukupan data, sebaran pagi/siang, nama berkas kembar lintas kelas | n/a |
| 5 | Kolom `overlap_pct`, `background`, `source`, `validated` | n/a |
| 7.1, 7.3, 7.4 (baru) | Pemetaan ulang class ID Roboflow, pra-pemeriksaan data.yaml untuk Ultralytics, validasi label, `overlap_pct` otomatis | n/a |
| 8 | Kelas minoritas augmentasi otomatis | `MINORITY_CLASS_ID_OVERRIDE=1` |
| 9.3 (baru) | Seed/model dipilih dari *validation set*; sel 10 sampai 13 memakai `BEST_SEED_BY_VAL` | n/a |
| 11, 11b (baru) | Pencocokan nama berkas Roboflow diperbaiki; evaluasi per kondisi dengan evaluator Ultralytics (IoU) | n/a |
| 14 (baru) | Ekspor TFLite untuk Android **[D3]** | `RUN_EXPORT_TFLITE=False` |

### 0.3 Catatan Revisi v1.1 (Lembar Catatan KTA)

Revisi ini menyesuaikan PRD v1.0 dengan Lembar Catatan Komisi Tugas Akhir (KTA 1: Iwan Lesmana, M.Kom; KTA 2: Rio Priantama, M.TI) dan saran penyempurnaan lapangan. Rumusan masalah **tidak diubah**.

| Sumber | Permintaan / saran | Bagian PRD |
|--------|--------------------|------------|
| KTA 2 | Judul memakai "Deteksi dan Klasifikasi"; judul final yang disetujui memakai "(YOLOv8)" tanpa "Berbasis Android" | Judul, bagian 1, 14 |
| KTA 1 dan 2 | Pembagian dataset pada citra asli **sebelum** augmentasi (cegah *data leakage*) | FR-05, FR-06, 7.3, 10.6 |
| KTA 1 dan 2 | Tetapkan jumlah citra asli realistis (300-500 per kelas) | 5.1, 7.1, FR-02 |
| KTA 1 dan 2 | Skala kuantitatif tingkat tumpang tindih | 7.5, FR-11, FR-18, 9.2 |
| KTA 2 | Validasi jenis tanaman oleh ahli | 7.6, FR-17 |
| Saran tambahan | Komposisi latar belakang, jumlah tanaman per kelas, perkiraan citra terbuang saat pembersihan | 7.1, 7.2, FR-02 |
| Saran tambahan | Prototipe aplikasi Android sebagai luaran (**bersyarat**, menunggu persetujuan pembimbing) | D3, 8.5, 9.5, FR-19 s.d. FR-21 |

**Keputusan terbuka:** D1 (kelas "Tidak Terdefinisi"), D2 (pelatihan dari awal atau *transfer learning*), D3 (prototipe Android). **D4 (penamaan kelas) sudah diputuskan**, lihat bagian 5. Butir bertanda **[D3]** hanya berlaku bila D3 disetujui; bila ditolak, hapus butir tersebut dan dokumen tetap utuh.

---

## 1. Ringkasan Eksekutif

Penelitian ini membangun dan mengevaluasi model deteksi serta klasifikasi jenis tanaman hias Bromelia menggunakan **YOLOv8 (Ultralytics) yang dilatih dari awal (*training from scratch*, tanpa bobot pralatih dan tanpa *transfer learning*)**. Data berupa citra primer yang diambil langsung di Rumah Bunga Adenium Landscape pada kondisi persemaian nyata (pencahayaan alami, latar belakang kompleks, tanaman tumpang tindih), dengan target 300-500 citra asli bersih per kelas sebelum augmentasi. Jenis tanaman divalidasi oleh pengelola/ahli.

Luaran penelitian adalah model terlatih (`best.pt`), laporan evaluasi kuantitatif, dan analisis pengaruh kondisi lingkungan terhadap kinerja model. **[D3]** Model terbaik dapat diimplementasikan sebagai prototipe aplikasi Android untuk deteksi jenis. Seluruh kode pipeline (pembersihan data sampai inferensi) dikumpulkan dalam satu notebook, **`main.ipynb`**. Penelitian **tidak** mencakup pengembangan aplikasi inventarisasi lengkap (database stok, harga, manajemen). **[D3]** Prototipe Android hanya pendukung (deteksi jenis lewat kamera dan galeri) dan tidak mengubah rumusan masalah.

---

## 2. Latar Belakang dan Masalah

### 2.1 Kondisi Saat Ini
- Bromelia memiliki keragaman jenis tinggi dengan kemiripan morfologi (pola roset, tekstur daun, kombinasi warna).
- Identifikasi dan inventarisasi di Rumah Bunga Adenium Landscape dilakukan **manual** melalui pengamatan visual pegawai.
- Dampaknya: efisiensi waktu rendah, ketergantungan pada keahlian individu, risiko *human error*, kesalahan penataan label, serta ketidaksesuaian pencatatan stok dan penetapan harga jual.
- Lokasi persemaian bersifat kompleks: intensitas cahaya beragam, latar belakang tanah/rak tidak steril, tanaman rapat dan tumpang tindih.

### 2.2 Research Gap
Implementasi arsitektur *deep learning* deteksi objek *real-time* (YOLOv8) untuk membedakan jenis tanaman hias berstruktur rumit pada lingkungan budidaya alami masih minim. Sebagian besar penelitian terdahulu memakai dataset sekunder dengan latar polos dan pencahayaan terkontrol.

### 2.3 Rumusan Masalah
1. Bagaimana mengimplementasikan dan mengonfigurasi YOLOv8 untuk mendeteksi dan mengklasifikasikan jenis tanaman Bromelia secara presisi di Rumah Bunga Adenium Landscape?
2. Bagaimana tingkat akurasi dan kinerja model YOLOv8 (Precision, Recall, F1-Score, mAP) dalam membedakan jenis Bromelia pada kondisi persemaian nyata?
3. Bagaimana pengaruh variasi kondisi lingkungan (intensitas cahaya, latar belakang kompleks, tumpang tindih tanaman) terhadap kinerja deteksi dan klasifikasi? *(Tingkat tumpang tindih diukur dengan skala kuantitatif, lihat 7.5.)*

---

## 3. Tujuan

### 3.1 Tujuan Utama
Membangun, mengimplementasikan, dan mengevaluasi model deteksi serta klasifikasi jenis tanaman hias Bromelia berbasis YOLOv8 guna meningkatkan efisiensi dan keakuratan inventarisasi di Rumah Bunga Adenium Landscape.

### 3.2 Tujuan Khusus
| ID | Tujuan Khusus |
|----|---------------|
| T1 | Mengumpulkan data primer melalui wawancara pengelola dan observasi lokasi, dilanjutkan pengambilan citra tanaman (target 300-500 citra asli bersih per kelas) serta validasi jenis tanaman oleh pengelola/ahli. |
| T2 | Melakukan pembagian dataset pada citra asli, pra-pemrosesan, anotasi *bounding box*, dan augmentasi hanya pada data latih untuk membentuk dataset format YOLOv8. |
| T3 | Melatih YOLOv8 **dari awal (tanpa bobot pralatih)** dan melakukan penyesuaian hiperparameter. |
| T4 | Mengukur kinerja model: Precision, Recall, F1-Score, mAP@0.5, mAP@0.5:0.95, *Confusion Matrix*. |
| T5 | Menganalisis pengaruh pencahayaan, latar belakang kompleks, dan tingkat tumpang tindih (berdasarkan skala kuantitatif) terhadap kinerja, serta mengidentifikasi pasangan kelas yang sering tertukar. |
| T6 **[D3]** | Mengimplementasikan model terbaik ke dalam prototipe aplikasi Android untuk mendeteksi jenis tanaman Bromelia secara langsung melalui kamera. |

---

## 4. Ruang Lingkup

### 4.1 In Scope
- Deteksi dan klasifikasi jenis Bromelia pada citra statis.
- Algoritma utama: YOLOv8 (Ultralytics), pelatihan dari awal.
- Pengumpulan data primer di satu lokasi (Rumah Bunga Adenium Landscape).
- Anotasi *bounding box*, augmentasi, pelatihan, evaluasi kuantitatif, dan analisis per kondisi lingkungan.
- Pustaka: Python, PyTorch, OpenCV, Ultralytics, Roboflow.
- Validasi jenis tanaman oleh pengelola/ahli sebagai syarat kelayakan label.
- **[D3]** Ekspor model terbaik ke TFLite dan prototipe aplikasi Android (Kotlin, CameraX) dengan inferensi *on-device*; pengujian meliputi *black-box testing*, FPS, dan waktu inferensi.

### 4.2 Out of Scope
- Aplikasi inventarisasi lengkap (database stok, harga, manajemen). Aplikasi Android hanya masuk cakupan bila D3 disetujui, sebatas prototipe deteksi jenis.
- Ekspor dan *deployment* model (ONNX, TFLite, dan sejenisnya), kecuali ekspor TFLite untuk prototipe Android bila D3 disetujui.
- Penggunaan bobot pralatih dan *transfer learning*.
- Pengujian pada persemaian atau lokasi lain.
- Pengenalan jenis tanaman di luar kelas target sebagai kelas terklasifikasi.
- Video *real-time* sebagai bagian dari evaluasi utama (YOLO dipilih karena mampu *real-time*, namun evaluasi dilakukan pada citra statis). Pada prototipe Android **[D3]**, kinerja *real-time* hanya diukur melalui FPS dan waktu inferensi, bukan mAP.

---

## 5. Kelas Target

Data mentah berada pada `raw_dataset/`, satu folder per kelas (jumlah mentah per 28 November 2026). Angka berasal dari jumlah *item* per folder dan perlu diverifikasi sebagai jumlah berkas gambar saja.

| ID | Nama kelas model (nama latin) | Nama umum (keterangan) | Folder `raw_dataset/` | Citra Mentah |
|----|-------------------------------|------------------------|-----------------------|--------------|
| 0 | *Neoregelia punctatissima* | Polkadot (nama pedagang Indonesia); "Tokek" pada proposal awal | `Bromelia Polkadot` | 822 |
| 1 | *Neoregelia johannis* | Hijau (nama pedagang Indonesia) | `Bromelia Hijau` | 1.190 |
| 2 | *Vriesea carinata* | Ekor Naga (nama botani Indonesia) | `Bromelia Vriesea carinata` | 1.619 |
| 3 | *Neoregelia carolinae* | Tricolor (nama botani Indonesia) | `Bromelia Neoregelia carolinae` | 1.908 |
| 4 | Tidak Terdefinisi | (lihat D1) | `Tidak Terdefinisi` | 526 |
| | **Total** | | | **6.065** |

> **Keputusan D4 (selesai): penamaan kelas.**
> - **Nama latin dipakai sebagai nama kelas** di seluruh dokumen, notebook, `data.yaml`, dan laporan. Nama pedagang/botani Indonesia hanya keterangan.
> - Model dilatih dengan nama latin, dan keluarannya ditampilkan **berdua** (contoh: *Neoregelia johannis (Hijau)*) lewat `COMMON_NAMES`, `DISPLAY_NAMES`, `labels_display.txt`, dan `species_info.json` (FR-22). Dengan begitu model dan aplikasi "mengenal" kedua nama.
> - Folder lama *Fireball* tidak lagi menjadi kelas; ID 1 sekarang *Neoregelia johannis*. Label atau anotasi lama untuk Fireball tidak berlaku. Konfirmasikan bila Fireball ingin dipertahankan sebagai kelas tambahan.
> - Nama umum sering berbeda antar pedagang dan ahli, sehingga validasi jenis tetap dilakukan oleh pengelola/ahli (7.6).

> **Keputusan terbuka (D1):** perlakuan kelas "Tidak Terdefinisi".
> - **Opsi A (default dokumen ini):** dijadikan kelas ke-5 (`nc: 5`).
> - **Opsi B:** dijadikan citra *background* tanpa label (YOLOv8 menerima citra tanpa anotasi untuk menekan *false positive*), sehingga `nc: 4` dan lebih selaras dengan proposal.
>
> Pilih satu bersama pembimbing sebelum anotasi dimulai.
>
> **Pertimbangan tambahan (KTA 2):** kelas heterogen tidak dapat divalidasi sebagai satu "jenis" oleh ahli, dan jumlahnya (526 mentah) berpotensi di bawah batas 300 setelah pembersihan. Opsi B lebih mudah dipertanggungjawabkan dan sesuai dengan empat jenis pada proposal.

> **Keputusan terbuka (D2):** pelatihan dari awal atau *transfer learning*.
> - Proposal yang sudah ACC masih menyebut *transfer learning* (bobot pralatih Ultralytics), sedangkan PRD v1.0 memilih pelatihan dari awal.
> - Dengan 300-500 citra per kelas, pelatihan dari awal berisiko menghasilkan akurasi rendah. Pelatihan dari awal tetap dapat dipertahankan bila ada alasan ilmiah yang disepakati pembimbing.
> - Opsi aman: tetap dari awal sebagai eksperimen utama, ditambah pembanding *pretrained* (FR-15), lalu revisi proposal sesuai bagian 14. Putuskan bersama pembimbing sebelum pelatihan.

> **Keputusan terbuka (D3):** prototipe aplikasi Android.
> - Batasan Luaran proposal saat ini menyatakan pengembangan aplikasi tidak termasuk cakupan, jadi D3 membutuhkan persetujuan pembimbing dan revisi proposal.
> - Bila ditolak, hapus semua butir bertanda **[D3]**.

> **Catatan konsistensi proposal:** proposal bertanda tangan 2 November 2026 menyebut *Aechmea fasciata* (Bromelia Ekor Naga), *Neoregelia carolinae* 'Tricolor', *Neoregelia punctatissima* (Bromelia Tokek), dan *Neoregelia* 'Fireball' (Bromelia Merah). Kelas aktual: *Neoregelia punctatissima* (Polkadot), *Neoregelia johannis* (Hijau), *Vriesea carinata* (Ekor Naga), *Neoregelia carolinae* (Tricolor). Lihat bagian 14.

### 5.1 Target Jumlah Data per Kelas (KTA 1 dan 2)

Jumlah citra asli ditetapkan **minimal 300, target ±400, maksimal 500 per kelas** setelah pembersihan dan sebelum augmentasi. Perkiraan sisa setelah pembersihan memakai asumsi 15-40% terbuang (tertinggi bila banyak frame video).

| Kelas | Citra Mentah | Perkiraan Bersih | Tindakan |
|-------|--------------|------------------|----------|
| *Neoregelia punctatissima* (Polkadot) | 822 | ±495-700 | Pilih ≤ 500 |
| *Neoregelia johannis* (Hijau) | 1.190 | ±715-1.010 | Pilih ≤ 500 |
| *Vriesea carinata* (Ekor Naga) | 1.619 | ±970-1.375 | Pilih ≤ 500 |
| *Neoregelia carolinae* (Tricolor) | 1.908 | ±1.145-1.620 | Pilih ≤ 500 |
| Tidak Terdefinisi (D1 Opsi A) | 526 | ±315-445 | Dekat batas 300; lihat D1 |

Seluruh kelas jenis sudah melampaui batas 300-500, sehingga masalahnya adalah kelebihan dan ketimpangan data: rasio kelas terbesar terhadap terkecil ±2,3 kali (1.908 banding 822). Pembatasan ke maksimal 500 per kelas mengatasi ketimpangan dan menurunkan beban anotasi dari ±6.000 menjadi sekitar 2.000 citra (Opsi B) atau 2.300-2.450 citra (Opsi A). Pemilihan subset mengutamakan keragaman (`plant_id`, sesi, latar, pencahayaan, tumpang tindih), bukan acak murni, dan frame video dibatasi maksimal ±40% per kelas. Sisa citra dipindah ke `raw_dataset_cadangan/` dan tidak dipakai tanpa persetujuan pembimbing.

### 5.2 Penamaan Kelas dan Tampilan Nama Ganda

Model mengenali jenis lewat **class ID** (0 sampai 4). Tiap ID dipetakan tetap ke nama latin dan nama umum, sehingga hasil deteksi bisa ditampilkan dengan kedua nama dan pengguna yang mengenal "Hijau", "Polkadot", "Ekor Naga", atau "Tricolor" tetap mendapat jawaban yang sama dengan nama latinnya.

| Konteks | Nama yang dipakai |
|---|---|
| Nama kelas model, `data.yaml`, label YOLO, `metadata.csv`, kode | **Nama latin** (contoh `Neoregelia johannis`) |
| Pencocokan folder `raw_dataset/` | Keyword nama latin **dan** nama umum: `punctatissima`, `polkadot`, `tokek`, `johannis`, `hijau`, `carinata`, `ekor naga`, `carolinae`, `tricolor` |
| Roboflow | Disarankan nama latin. Sel 7.1 juga mengenali nama umum dan awalan "Bromelia", lalu memetakan ulang class ID otomatis; nama kelas lama *Fireball* ditolak |
| Hasil inferensi di notebook | `Nama latin (nama umum)`, mis. *Neoregelia johannis (Hijau)*; dimatikan dengan `SHOW_COMMON_NAME=False` |
| Ekspor Android | `labels.txt` (nama latin, urutan = class ID), `labels_display.txt` (nama latin + nama umum), `species_info.json` |
| Laporan dan skripsi | Pertama kali: *Neoregelia johannis* (Bromelia Hijau); selanjutnya nama latin. Tabel per kelas memuat kolom nama umum (`reports/class_names.csv`). Nama latin ditulis miring |

Isi `species_info.json` (nama saja; fakta botani lain diisi peneliti):

```json
[
  {"id": 0, "latin": "Neoregelia punctatissima", "common_names": ["Polkadot", "Tokek"]},
  {"id": 1, "latin": "Neoregelia johannis",      "common_names": ["Hijau"]},
  {"id": 2, "latin": "Vriesea carinata",          "common_names": ["Ekor Naga"]},
  {"id": 3, "latin": "Neoregelia carolinae",      "common_names": ["Tricolor"]},
  {"id": 4, "latin": "Tidak Terdefinisi",         "common_names": []}
]
```

---

## 6. Persyaratan Fungsional

| ID | Persyaratan | Prioritas |
|----|-------------|-----------|
| FR-01 | Citra tersusun per kelas pada `raw_dataset/` dengan penamaan berkas konsisten (data baru: `jenis_tanamanID_sesi_frame`, mis. `vriesea-carinata_t01_pagi_0001.jpg`; data lama tidak perlu diganti nama) dan metadata sesi/tanaman (lihat 7.2). | Must |
| FR-02 | Pembersihan data: deteksi berkas corrupt, duplikat byte identik (MD5), citra blur (varians Laplacian), dan near-duplicate (*difference hash*). Tambahan v1.1: citra terlalu gelap/terang, objek terpotong berat, dan jenis tidak terkonfirmasi ahli. Log jumlah citra per tahap dan per alasan (mentah, dibuang per alasan, diterima) sebagai bukti proses pembersihan. | Must |
| FR-03 | Pra-pemrosesan: penyesuaian resolusi ke 640 x 640 piksel. | Must |
| FR-04 | Anotasi *bounding box* per objek tanaman dengan Roboflow, ekspor format YOLOv8. | Must |
| FR-05 | Pembagian dataset 70/20/10 per kelas **pada citra asli hasil pembersihan, sebelum augmentasi**, dengan pencegahan *data leakage*: satu tanaman/sesi/video hanya berada di satu subset. | Must |
| FR-06 | Augmentasi **hanya pada data latih**: rotasi, *horizontal flip*, penyesuaian kecerahan; augmentasi tambahan untuk kelas minoritas. *Validation* dan *testing set* tidak diaugmentasi. | Must |
| FR-07 | Berkas `data.yaml` sesuai format Ultralytics. | Must |
| FR-08 | Pelatihan YOLOv8 dari berkas arsitektur `.yaml` (tanpa bobot pralatih), dengan *early stopping* dan penyimpanan `best.pt`/`last.pt`. | Must |
| FR-09 | Penyesuaian hiperparameter (*learning rate*, *batch size*, *epoch*) terdokumentasi, memakai set validasi. | Must |
| FR-10 | Evaluasi pada *testing set* (hanya sekali pada konfigurasi final): Precision, Recall, F1-Score, mAP@0.5, mAP@0.5:0.95, *Confusion Matrix*, metrik per kelas. | Must |
| FR-11 | Analisis per kondisi lingkungan: pencahayaan (pagi vs siang) dan tingkat tumpang tindih (skala kuantitatif 7.5). Metrik per kelompok dihitung dengan evaluator Ultralytics (pencocokan IoU) pada subset *testing set*, bukan estimasi kasar (lihat 10.6 butir 3). | Must |
| FR-12 | Analisis kesalahan: pasangan kelas paling sering tertukar dan inspeksi visual prediksi salah. | Must |
| FR-13 | Inferensi pada citra baru dengan visualisasi *bounding box*, label, dan skor keyakinan. | Should |
| FR-14 | Pelatihan ulang dengan beberapa *random seed* dan pelaporan *mean ± std*. | Should |
| FR-15 | Eksperimen pembanding *pretrained* vs *from scratch* sebagai analisis tambahan (terkait D2). | Should (perlu persetujuan pembimbing dan revisi proposal) |
| FR-16 | Seluruh kode pipeline (FR-02 sampai FR-14 dan FR-18) tersedia dan dapat dijalankan berurutan dalam `main.ipynb`, dengan parameter terpusat pada sel konfigurasi. | Must |
| FR-17 | Validasi jenis tanaman oleh pengelola/ahli: daftar `plant_id` per kelas diverifikasi, dengan bukti tertulis (7.6). | Must |
| FR-18 | Penghitungan otomatis `overlap_pct` dan kategori `overlap` (rendah/sedang/tinggi) dari label *bounding box* (7.5). | Must |
| FR-19 **[D3]** | Ekspor model terbaik ke TFLite (FP16 bila perlu) dan uji kesamaan prediksi sebelum dan sesudah ekspor. | Should |
| FR-20 **[D3]** | Prototipe Android: deteksi lewat kamera (*real-time*) dan galeri, tampilan *bounding box*, nama jenis, dan *confidence*. | Should |
| FR-21 **[D3]** | Pengujian aplikasi: *black-box testing*, FPS, dan waktu inferensi pada perangkat nyata; SUS opsional. | Should |
| FR-22 | Tampilan nama ganda: nama kelas model = nama latin; nama pedagang/botani Indonesia sebagai keterangan pada hasil inferensi (`COMMON_NAMES`), `labels_display.txt`, `species_info.json`, dan aplikasi Android. | Must |

---

## 7. Persyaratan Data

### 7.1 Pengambilan Citra
- Perangkat: kamera digital atau *smartphone*, tanpa *flash*.
- Sudut: *top-down*, *side-view*, dan miring (±45°); jarak dekat, sedang, dan jauh.
- Pencahayaan: alami, pagi dan siang hari, mencakup kondisi terang, teduh, dan sebagian bayangan.
- Kondisi: latar belakang kompleks, tanaman tunggal dan tumpang tindih.
- Hindari foto buram, terlalu gelap, dan objek terpotong (kecuali kasus tumpang tindih). Tidak ada orang atau wajah yang terlihat jelas.
- Latar belakang tidak dihapus atau diedit, karena kondisi nyata itulah yang diuji.

**Jumlah citra (KTA 1 dan 2).**
- Citra asli bersih per kelas: **minimal 300, target ±400, maksimal 500**, dihitung sebelum augmentasi (lihat 5.1).
- Foto mentah yang perlu diambil: ±500-540 per kelas, karena ±15-25% terbuang saat pembersihan (±30-40% bila berasal dari frame video).
- Contoh pembagian pada 400 citra/kelas: *train* ±280, *validation* ±80, *test* ±40. Angka aktual bergeser karena pembagian dilakukan per kelompok.

**Komposisi latar belakang per kelas.**

| Jenis latar | Porsi | Tujuan |
|-------------|-------|--------|
| Persemaian asli (rak, tanah, tanaman lain, selang, pot) | ±60% | Inti penelitian: latar kompleks |
| Tumpang tindih (rendah, sedang, tinggi; ±sepertiga tiap tingkat) | ±25% | Menjawab rumusan masalah 3 |
| Latar sederhana (lantai, tembok, plastik polos) | ±15% | Pembanding kondisi dasar |

**Aturan variasi.**
- Latar tidak boleh berkorelasi dengan kelas (contoh buruk: semua foto satu jenis di lantai marmer). Periksa tabel silang `class` × `background` sebelum pelatihan.
- Jumlah tanaman: **minimal 8-10 `plant_id` berbeda per kelas** (ideal 12), ±35-40 foto per tanaman. Bila lebih sedikit, tuliskan sebagai keterbatasan.
- Video: satu frame tiap 0,5 detik (Bagian 1.4). **Satu video = satu kelompok anti-leakage** dan satu tanaman. Porsi frame video maksimal ±40% per kelas; sisanya foto dari berbagai sesi.
- Sesi pemotretan: pagi dan siang, pada 2-3 hari berbeda (sekitar 4-6 sesi).

### 7.2 Metadata (diperlukan untuk analisis dan anti-leakage)
Setiap citra dicatat dalam `metadata.csv`:

| Kolom | Isi |
|-------|-----|
| `filename` | Nama berkas |
| `class` | Kelas |
| `session_id` | ID sesi pemotretan (tanggal + waktu) |
| `plant_id` | ID tanaman/pot (wajib; bila tidak diketahui, pakai ID sesi/video sebagai pengganti) |
| `lighting` | `pagi` / `siang` |
| `view` | `top-down` / `side-view` |
| `overlap_pct` | Persentase tumpang tindih, dihitung otomatis dari label (7.5) |
| `overlap` | `rendah` / `sedang` / `tinggi`, diturunkan dari `overlap_pct` |
| `background` | `persemaian` / `sederhana` |
| `source` | `foto` / `video` |
| `validated` | Status validasi jenis oleh pengelola/ahli (ya/tidak, tanggal) |

### 7.3 Pembagian Dataset
- Rasio **70% train / 20% validation / 10% test**, per kelas, dihitung pada **citra asli hasil pembersihan**.
- Pembagian berdasarkan **kelompok** (`session_id`/`plant_id`), bukan citra individual, agar foto hampir identik tidak tersebar di subset berbeda.
- Pembagian dilakukan **sebelum** augmentasi; augmentasi hanya untuk *train*. *Validation* dan *testing set* tidak diaugmentasi dan tidak memuat citra turunan dari citra *train*.
- *Testing set* dikunci dan tidak dipakai untuk penyetelan.
- Distribusi kondisi (pagi/siang, tingkat tumpang tindih) pada *testing set* harus cukup terwakili agar analisis FR-11 bermakna: target minimal ±20 citra uji per kelompok kondisi (agregat semua kelas). Bila kurang, atur ulang penempatan kelompok atau tambah sesi pemotretan khusus untuk *test*; bila tetap kurang, laporkan sebagai analisis eksploratori.
- Verifikasi otomatis: tidak ada `plant_id`/`session_id` yang muncul di lebih dari satu subset.

### 7.4 Anotasi
- Satu *bounding box* per tanaman Bromelia yang terlihat.
- Pedoman: kotak mencakup seluruh roset; objek terpotong > 50% oleh tepi citra atau tertutup berat boleh diabaikan (ditulis dalam pedoman anotasi).
- Kontrol kualitas: tinjau acak minimal 10% anotasi.

### 7.5 Skala Kuantitatif Tingkat Tumpang Tindih (KTA 1 dan 2)

Tingkat tumpang tindih dihitung otomatis dari label *bounding box* (FR-18):

1. Untuk setiap kotak *i* dalam satu citra, hitung rasio tutupan `o_i = luas(kotak_i ∩ kotak_j) / luas(kotak_i)`, diambil nilai terbesar terhadap kotak lain *j*.
2. Nilai tumpang tindih citra `overlap_pct` = `max(o_i)` (pendekatan konservatif). Citra dengan satu tanaman bernilai 0%.
3. Kategori:

| Kategori | `overlap_pct` |
|----------|---------------|
| Rendah | < 20% |
| Sedang | 20% sampai 50% |
| Tinggi | > 50% |

Catatan: kotak persegi cenderung melebihkan tutupan sebenarnya, jadi skala ini adalah definisi operasional. Periksa manual minimal 30 citra acak untuk memastikan kategori masuk akal, dan sepakati ambang 20%/50% dengan pembimbing. Tutupan oleh tanaman non-target tidak terhitung dan dicatat manual bila relevan.

### 7.6 Validasi Jenis oleh Ahli (KTA 2)

- Validator: pengelola Rumah Bunga Adenium Landscape atau pakar tanaman hias/botani.
- Objek validasi: daftar `plant_id` per kelas (bukan tiap citra) dan contoh foto tiap kelas. Ahli juga mengonfirmasi pemetaan nama latin dan nama umum pada tabel bagian 5 (*N. punctatissima* = Polkadot, *N. johannis* = Hijau, *V. carinata* = Ekor Naga, *N. carolinae* = Tricolor). Perhatian khusus pada tiga jenis *Neoregelia* yang mirip satu sama lain, dan pada *Vriesea carinata* yang dapat tertukar dengan jenis *Vriesea* lain.
- Bukti: berita acara atau surat validasi (nama, jabatan, tanggal, tanda tangan, daftar kelas) disimpan di `docs/validasi_ahli/` dan dilampirkan pada revisi proposal/skripsi.
- Citra dengan jenis meragukan dikeluarkan saat pembersihan (FR-02). Kolom `validated` pada `metadata.csv` diisi.

---

## 8. Spesifikasi Model dan Pelatihan

### 8.1 Pendekatan
- Framework: Ultralytics YOLOv8 (PyTorch).
- Inisialisasi: **bobot acak**, memakai `yolov8n.yaml` (atau `yolov8s.yaml`), **bukan** `yolov8n.pt`.
- Pelatihan dari awal membutuhkan lebih banyak *epoch* dan lebih rentan *overfitting* pada data terbatas; kompensasinya adalah augmentasi dan *early stopping*.

### 8.2 Konfigurasi Awal (baseline)

| Parameter | Nilai Awal |
|-----------|------------|
| Arsitektur | `yolov8n.yaml` (coba `yolov8s.yaml` bila sumber daya memadai) |
| Bobot pralatih | Tidak ada (`pretrained=False`) |
| `imgsz` | 640 |
| `epochs` | 300 |
| `patience` (early stopping) | 50 |
| `batch` | 16 (turunkan bila VRAM terbatas) |
| Optimizer | `auto` (atau SGD/AdamW) |
| `lr0` | 0.01 (disetel) |
| `seed` | 42 (ulangi dengan 123, 2024 untuk FR-14) |
| `deterministic` | `True` |

Variasi yang disetel: *learning rate*, *batch size*, *epoch*, dan ukuran model, dengan seleksi berdasarkan set validasi.

### 8.3 Contoh `data.yaml` (Opsi A, 5 kelas)

```yaml
path: ./dataset
train: images/train
val: images/val
test: images/test

nc: 5
names:
  0: Neoregelia punctatissima   # Polkadot
  1: Neoregelia johannis        # Hijau
  2: Vriesea carinata           # Ekor Naga
  3: Neoregelia carolinae       # Tricolor
  4: Tidak Terdefinisi
```

### 8.4 Contoh Skrip Pelatihan

Versi lengkap (multi-seed, penyetelan hiperparameter, pemilihan `best.pt`) ada di **`main.ipynb` bagian 9**. Cuplikan berikut hanya ilustrasi minimal.

```python
from ultralytics import YOLO

# Dari berkas arsitektur .yaml = bobot acak (training from scratch)
model = YOLO("yolov8n.yaml")

model.train(
    data="data.yaml",
    imgsz=640,
    epochs=300,
    patience=50,
    batch=16,
    pretrained=False,
    seed=42,
    deterministic=True,
    project="runs",
    name="bromelia_yolov8n_scratch",
)

# Evaluasi pada testing set (dijalankan sekali, konfigurasi final)
best = YOLO("runs/bromelia_yolov8n_scratch/weights/best.pt")
metrics = best.val(data="data.yaml", split="test", imgsz=640)
print(metrics.box.map50, metrics.box.map)
```

### 8.5 Ekspor dan Prototipe Android [D3]

Hanya berlaku bila D3 disetujui pembimbing.

| Aspek | Rancangan |
|-------|-----------|
| Model | `best.pt` terpilih; disarankan `yolov8n` agar ringan di HP |
| Ekspor | `model.export(format="tflite")`, kuantisasi FP16 bila perlu; `imgsz` dapat diturunkan ke 416/320 bila FPS rendah |
| Aplikasi | Android Studio, Kotlin, CameraX, interpreter TFLite; inferensi *on-device* (tanpa internet) |
| Fitur minimal | Deteksi kamera *real-time*, deteksi foto galeri, *bounding box*, nama jenis, *confidence*; halaman info singkat jenis (opsional) |
| Nama tampilan | Nama latin dan nama umum dari `species_info.json` dan `labels_display.txt` (FR-22) |
| Metode | *Prototyping* |
| Di luar fitur | Database stok, harga, dan inventarisasi lengkap |

Sebelum membangun aplikasi, bandingkan prediksi model `.pt` dan `.tflite` pada beberapa citra uji (FR-19) untuk memastikan ekspor/kuantisasi tidak merusak hasil.

---

## 9. Evaluasi

### 9.1 Metrik
- *Confusion Matrix*, Precision, Recall, F1-Score, mAP@0.5, mAP@0.5:0.95 (definisi mengacu Padilla et al., 2021).
- Dilaporkan agregat dan **per kelas**.
- Bila FR-14 dijalankan: *mean ± std* dari 3 seed.

### 9.2 Analisis per Kondisi Lingkungan (menjawab rumusan masalah 3)
| Dimensi | Kelompok | Output |
|---------|----------|--------|
| Pencahayaan | Pagi vs siang | Tabel metrik per kelompok |
| Tumpang tindih | Rendah (< 20%) / sedang (20-50%) / tinggi (> 50%), skala 7.5 | Tabel metrik per kelompok |
| Sudut | *Top-down* vs *side-view* | Tabel metrik (pelengkap) |
| Jenis latar | Persemaian vs sederhana | Tabel metrik (pelengkap) |

### 9.3 Analisis Kesalahan
- Pasangan kelas paling sering tertukar (dari *confusion matrix*, kemungkinan antar spesies *Neoregelia*).
- Galeri prediksi salah: *false positive*, *false negative*, dan salah kelas, dengan dugaan penyebab.

### 9.4 Kriteria Keberhasilan

Target berikut bersifat indikatif dan perlu disepakati dengan pembimbing:

| Metrik | Target Minimum | Target Ideal |
|--------|----------------|--------------|
| mAP@0.5 (agregat) | ≥ 0,70 | ≥ 0,85 |
| mAP@0.5:0.95 (agregat) | ≥ 0,50 | ≥ 0,65 |
| F1-Score per kelas | ≥ 0,65 | ≥ 0,80 |
| Selisih performa train vs val | Terdokumentasi dan dianalisis bila besar | Kecil |

Karena pelatihan dari awal, target yang tidak tercapai tetap dilaporkan secara jujur beserta analisis penyebabnya; ini tetap kontribusi ilmiah yang sah.

### 9.5 Evaluasi Prototipe Android [D3]

| Pengujian | Cara | Keluaran |
|-----------|------|----------|
| *Black-box testing* | Skenario fitur (buka kamera, deteksi, galeri, izin kamera, objek tidak ditemukan) | Tabel skenario dan hasil lulus/gagal |
| FPS dan waktu inferensi | Diukur pada minimal 1-2 perangkat Android fisik, dengan spesifikasi dicatat | Tabel FPS dan latensi (ms) |
| Kesesuaian hasil | Perbandingan prediksi `.pt` vs `.tflite` pada citra uji | Catatan selisih |
| Kuesioner SUS (opsional) | Diisi pegawai persemaian | Skor SUS |

Metrik mAP tetap berasal dari evaluasi model pada *testing set* (bagian 9.1), bukan dari aplikasi.

---

## 10. Struktur Repositori

```
Klasifikasi_Jenis_Tanaman_Bromelia/
├── raw_dataset/                  # data mentah per kelas
├── raw_dataset_cadangan/         # sisa citra di luar batas 500/kelas (tidak dipakai)
├── dataset/                      # hasil ekspor format YOLOv8
│   ├── images/{train,val,test}/
│   └── labels/{train,val,test}/
├── metadata.csv
├── data.yaml
├── main.ipynb                    # seluruh kode pipeline (lihat 10.1)
├── prepared_640/                 # citra bersih 640x640 untuk diunggah ke Roboflow
├── annotated_export/             # hasil ekspor Roboflow (format YOLOv8)
├── runs/                         # keluaran Ultralytics
├── reports/                      # tabel, grafik, confusion matrix
├── android/                      # [D3] proyek aplikasi Android
├── docs/
│   └── validasi_ahli/            # berita acara validasi jenis oleh pengelola/ahli
├── PRD.md
└── README.md
```

### 10.1 Notebook `main.ipynb`

Satu notebook memuat seluruh kode eksperimen. Jalankan dari akar repositori (folder yang berisi `raw_dataset/`).

| Bagian | Isi | Persyaratan |
|--------|-----|-------------|
| 1 | Setup, path, daftar kelas, parameter global (`UNDEFINED_AS_CLASS`, `BLUR_THRESHOLD`, `SPLIT_RATIO`, dan lainnya) | FR-16 |
| 2 | Pemindaian data mentah dan pembacaan waktu pemotretan (EXIF) | FR-01 |
| 3 | Pembersihan data: corrupt, MD5, blur (varians Laplacian; normalisasi resolusi opsional), near-duplicate (dHash); sel 3.5: filter kecerahan/ukuran dan `select_subset` maksimal 500/kelas; log per alasan | FR-02 |
| 4 | Pengelompokan sesi (satu video satu kelompok), pemilihan subset, pembagian 70/20/10 per sesi **sebelum augmentasi**; sel 4.1: verifikasi anti-leakage | FR-05 |
| 5 | Pra-pemrosesan 640x640 (*letterbox*) dan penulisan `metadata.csv` (termasuk `background`, `source`, `validated`) | FR-03 |
| 6 | Petunjuk anotasi di Roboflow (langkah manual) | FR-04 |
| 7 | Penyusunan dataset YOLO dari hasil anotasi dan pembuatan `data.yaml`; sel 7.1: pemetaan ulang class ID Roboflow; 7.3: pra-pemeriksaan Ultralytics; 7.4: validasi label dan `overlap_pct` otomatis | FR-07, FR-18 |
| 8 | Augmentasi data latih (hanya train, setelah pembagian) dan penyeimbangan kelas minoritas (otomatis) | FR-06 |
| 9 | Pelatihan from scratch, penyetelan hiperparameter (opsional), multi-seed, kurva pelatihan; sel 9.3: pemilihan seed dari *validation set* | FR-08, FR-09, FR-14 |
| 10 | Evaluasi pada data uji (agregat, per kelas, *mean ± std*; test dikunci, tidak dipakai memilih model) | FR-10 |
| 11 | Analisis per kondisi lingkungan: estimasi kasar (sel lama) dan **sel 11b** evaluasi per subset dengan evaluator Ultralytics (IoU), memakai `overlap_pct` dari label (7.5) | FR-11, FR-18 |
| 12 | Analisis kesalahan: *confusion matrix*, pasangan tertukar, galeri error | FR-12 |
| 13 | Inferensi pada citra baru | FR-13 |
| 14 **[D3]** | Ekspor TFLite, `labels.txt`, dan uji kesamaan prediksi `.pt` vs `.tflite` (aktif dengan `RUN_EXPORT_TFLITE=True`) | FR-19 |

**Langkah manual di luar notebook:** (1) anotasi *bounding box* di Roboflow dan ekspor ke `annotated_export/` tanpa augmentasi; (2) mengisi kolom `view` dan `background` pada `metadata.csv` (`overlap` dihitung otomatis dari label; `lighting` terisi otomatis dari jam pemotretan dan dapat dikoreksi); (3) validasi jenis oleh pengelola/ahli (7.6). Bagian bertanda *(baru v1.1)* perlu ditambahkan ke notebook.

**Parameter yang perlu diputuskan sebelum menjalankan:** `UNDEFINED_AS_CLASS` (keputusan D1), `SEEDS` (satu seed atau `[42, 123, 2024]`), `MODEL_YAML` (`yolov8n.yaml` atau `yolov8s.yaml`), `RUN_TUNING`, `MAX_PER_CLASS` dan `MIN_PER_CLASS` (baru), serta `OVERLAP_BINS` (baru).

### 10.2 Arsitektur Kode dan Batas Sistem

Implementasi saat ini adalah **pipeline riset berbasis satu notebook**, bukan aplikasi berlapis, API, atau paket Python. Tidak ada direktori `src/` atau modul `.py` aplikasi; konfigurasi, fungsi pemrosesan, pelatihan, evaluasi, dan inferensi berada berurutan di `main.ipynb`. Notebook dijalankan dari direktori akar proyek karena path data dibentuk dari direktori kerja saat ini (`Path('.').resolve()`).

```mermaid
flowchart TD
    A["raw_dataset/{kelas}/{foto atau video}"] --> B["Bagian 1: setup, konfigurasi, ekstraksi video"]
    B --> C["Bagian 2: scan, EXIF, waktu dari nama file"]
    C --> D["Bagian 3: validasi, MD5, blur, dHash"]
    D --> E["Bagian 4: ID sesi dan split kelompok 70/20/10"]
    E --> F["Bagian 5: letterbox 640x640 dan metadata.csv"]
    F --> G["Roboflow: anotasi manual dan ekspor YOLO"]
    G --> H["Bagian 7: annotated_export ke dataset/ dan data.yaml"]
    H --> I["Bagian 8: augmentasi train dan label YOLO"]
    I --> J["Bagian 9: YOLOv8 dari YAML, satu run per seed"]
    J --> K["Bagian 10: evaluasi, metrik dan confusion matrix"]
    K --> L["Bagian 11-12: analisis kondisi dan kesalahan"]
    K --> M["Bagian 13: inferensi dan visualisasi"]
    D --> R["reports/"]
    F --> P["prepared_640/ dan metadata.csv"]
    J --> Q["runs/{nama_run}/weights/best.pt"]
    K --> R
    L --> R
    M --> R
```

Komponen di luar notebook adalah folder data dan hasil (`raw_dataset/`, `prepared_640/`, `annotated_export/`, `dataset/`, `runs/`, `reports/`), Ultralytics/PyTorch sebagai runtime model, serta Roboflow untuk langkah anotasi manual. Notebook tidak mengunggah anotasi ke Roboflow melalui API dan tidak menyediakan UI, layanan inferensi, maupun deployment model (kecuali ekspor TFLite pada bagian 14 bila D3 disetujui; aplikasi Android berada di luar notebook, pada folder `android/`).

### 10.3 Alur Notebook: Masukan, Proses, dan Keluaran

| Bagian notebook | Tanggung jawab implementasi | Masukan utama | Keluaran / efek samping |
|-----------------|------------------------------|---------------|-------------------------|
| 1.1–1.3 | Memasang dependensi tambahan di Colab bila diperlukan, mengecek GPU, menyiapkan akses arsip di Colab, mengimpor library, mendefinisikan path/kelas/parameter | Lingkungan Python dan folder proyek | Membuat `reports/` dan `runs/` bila belum ada; konfigurasi eksperimen di memori |
| 1.4 | Mengekstrak satu frame video tiap 0,5 detik ke folder kelas yang sama | Berkas video di `raw_dataset/` | Berkas JPG baru di `raw_dataset/<kelas>/` |
| 2 | Memindai citra, membaca waktu EXIF atau timestamp nama file, dan mengestimasi kategori waktu pencahayaan | Isi `raw_dataset/` | Tabel data mentah `df_raw` di memori |
| 3 | Memeriksa citra rusak, menghapus duplikat MD5, menyaring blur dengan varians Laplacian, dan menyaring near-duplicate dHash dalam kelas | `df_raw` dan citra mentah | `df_clean`, `reports/cleaning_log.csv`, grafik distribusi blur |
| 4 | Membentuk `session_id` dari pola burst/timestamp/nama file; membagi sesi dalam tiap kelas ke train/val/test | `df_clean` | Kolom `session_id`/`split` dan ringkasan pembagian di memori |
| 5 | Menjaga aspek rasio dan memberi padding abu-abu (114) sampai 640 x 640; menyusun metadata | Data bersih yang telah dibagi | `prepared_640/<split>/<kelas>/`, `metadata.csv`, contoh preprocessing |
| 6 | Menjelaskan proses anotasi bounding box yang dilakukan manual | Citra `prepared_640/` | Tidak ada pemrosesan anotasi otomatis; pengguna mengunggah dan mengekspor dari Roboflow |
| 7 | Menyalin split ekspor Roboflow (`valid` dipetakan menjadi `val`) dan menyusun konfigurasi dataset | `annotated_export/` dalam format YOLO | `dataset/images/{train,val,test}/`, `dataset/labels/{train,val,test}/`, `data.yaml` |
| 8 | Menerapkan transformasi citra dan mengubah koordinat label YOLO secara konsisten | Hanya gambar dan label di `dataset/.../train/` | Gambar/label augmentasi tambahan pada train; validation dan test tidak diaugmentasi |
| 9 | Membuat objek `YOLO(MODEL_YAML)`, melatih per seed, dan bila diminta menjalankan tuning | `data.yaml` dan dataset YOLO | `runs/<nama_run>/weights/best.pt` serta keluaran Ultralytics (misalnya `last.pt`, `results.csv`, grafik) |
| 10 | Menghitung metrik agregat dan per kelas; memilih seed untuk confusion matrix | Bobot tiap run dan split test | `reports/evaluation_metrics.csv`, `reports/per_class_metrics.csv`, confusion matrix |
| 11 | Mengelompokkan prediksi berdasarkan `lighting`, `overlap`, dan `view` yang tersedia | `metadata.csv`, label/prediksi test, bobot model | `reports/condition_analysis.csv` dan grafik bila tersedia |
| 12 | Memeriksa prediksi pada test, mencatat false positive/salah kelas dan membuat visualisasi error | Bobot model dan test set | `reports/error_analysis.csv` dan galeri visual |
| 13 | Menjalankan prediksi citra, menggambar kotak, nama kelas, dan confidence | Citra masukan dan `best.pt` terpilih | Visualisasi inferensi; contoh juga disimpan sebagai `reports/inference_samples.png` |

**Kontrak data utama:** label mengikuti format YOLO `class_id x_center y_center width height` dengan koordinat ternormalisasi; pasangan berkas citra/label dibedakan oleh nama dasar yang sama. `data.yaml` menunjuk ke tiga split dan menyediakan jumlah serta nama kelas. `metadata.csv` menghubungkan nama citra dengan kelas, waktu/sesi, split, dan kolom kondisi (`lighting`, `view`, `overlap`) yang dipakai analisis.

### 10.4 Parameter dan Pilihan Implementasi Aktif

Nilai default yang dibaca dari konfigurasi notebook saat ini:

| Parameter | Default kode | Makna |
|-----------|--------------|-------|
| `UNDEFINED_AS_CLASS` | `True` | Kelas "Tidak Terdefinisi" dimasukkan sehingga konfigurasi memiliki 5 kelas |
| `MODEL_YAML` | `yolov8n.yaml` | Arsitektur nano; model dibuat dari YAML, bukan file bobot pralatih |
| `IMG_SIZE` | `640` | Resolusi masukan model dan hasil preprocessing |
| `EPOCHS` / `PATIENCE` | `300` / `50` | Batas epoch dan early stopping Ultralytics |
| `BATCH` | `16` | Ukuran batch pelatihan/evaluasi |
| `SEEDS` | `[42, 123, 2024]` | Run pelatihan untuk pelaporan lintas seed |
| `SPLIT_RATIO` | `[0.7, 0.2, 0.1]` | Target rasio train/validation/test |
| `BLUR_THRESHOLD` / `DHASH_THRESHOLD` | `100` / `5` | Ambang Laplacian variance dan jarak Hamming dHash |
| `RUN_TUNING` | `False` | Hyperparameter tuning tidak berjalan kecuali diaktifkan |
| `MAX_PER_CLASS` / `MIN_PER_CLASS` *(sel 1.3b)* | `500` / `300` | Batas citra asli bersih per kelas (KTA) |
| `OVERLAP_BINS` *(sel 1.3b)* | `[20, 50]` | Batas persen kategori rendah/sedang/tinggi |
| `RUN_SELECTION` / `RUN_EXTRA_FILTERS` *(sel 1.3b)* | `True` / `True` | Pemilihan subset dan filter kecerahan/ukuran |
| `BRIGHTNESS_MIN` / `BRIGHTNESS_MAX` / `MIN_SIDE` *(sel 1.3b)* | `40` / `220` / `320` | Ambang filter tambahan |
| `BLUR_NORMALIZE_SIDE` *(sel 1.3b)* | `None` | `None` = skor blur resolusi asli (lama); 640 = disarankan agar adil antar foto dan video |
| `SESSION_WINDOW_MINUTES` / `VIDEO_FRAMES_PER_GROUP` *(sel 1.3b)* | `10` / `None` | Jendela sesi dan grup video (lama: `1` / `15`) |
| `MINORITY_CLASS_ID_OVERRIDE` *(sel 1.3b)* | `None` | `None` = otomatis dari jumlah kotak label train |
| `CLASS_ALIASES` *(sel 1.3)* | `{}` | Alias manual folder ke class ID bila ada folder yang tidak cocok dengan keyword; `COMMON_NAMES`/`SHOW_COMMON_NAME` mengatur nama umum |
| `RUN_EXPORT_TFLITE` *(sel 1.3b)* | `False` | Ekspor TFLite [D3] |

Konfigurasi kelas pada `data.yaml` yang saat ini tersimpan di repositori memakai `nc: 5` dan cocok dengan default `UNDEFINED_AS_CLASS=True`. Jika pilihan kelas diubah, notebook perlu dijalankan ulang dan ekspor anotasi, label class ID, serta `data.yaml` harus konsisten.

### 10.5 Pustaka, Runtime, dan Integrasi Eksternal

| Pustaka / komponen | Status | Peran pada project |
|--------------------|--------|--------------------|
| Python standard library: `os`, `sys`, `re`, `hashlib`, `shutil`, `random`, `warnings`, `pathlib`, `datetime`, `collections` | Dipakai langsung | Path/berkas, pencocokan pola timestamp, MD5, operasi file, seed/acak, waktu, dan koleksi data |
| `ultralytics` | Dipakai langsung | Antarmuka `YOLO` untuk membangun model dari YAML, `train`, `tune` opsional, `val`, dan `predict` |
| `torch` | Dipakai langsung | Pengecekan ketersediaan akselerasi CUDA; backend tensor/model digunakan Ultralytics |
| `torchvision` | Dependensi dideklarasikan; bukan impor langsung notebook | Komponen ekosistem PyTorch yang dapat dibutuhkan runtime computer vision |
| `opencv-python` (`cv2`) | Dipakai langsung | Membaca/menulis citra dan video, ekstraksi frame, Laplacian blur, resize/letterbox, augmentasi, dan menggambar hasil deteksi |
| `numpy` | Dipakai langsung | Operasi array/piksel, brightness transform, dan agregasi numerik |
| `pandas` | Dipakai langsung | Tabel citra, metadata, split, log pembersihan, serta hasil metrik |
| `Pillow` (`PIL`) | Dipakai langsung | Verifikasi/dekode citra dan pembacaan EXIF |
| `imagehash` | Dipakai langsung | Difference hash (dHash) untuk mencari near-duplicate |
| `PyYAML` (`yaml`) | Dipakai langsung | Menyusun/menyimpan konfigurasi dataset `data.yaml` |
| `tqdm` | Dipakai langsung | Progress bar untuk pemrosesan data |
| `matplotlib` | Dipakai langsung | Grafik preprocessing, training, evaluasi, analisis kondisi/error, dan inferensi |
| `seaborn` | Diimpor tetapi tidak digunakan oleh kode notebook saat ini | Belum ada fungsi aktif yang bergantung padanya |
| `scikit-learn` (`GroupShuffleSplit`) | Dideklarasikan dan diimpor; tidak dipakai oleh fungsi pembagian aktif | Pembagian sesi aktual memakai fungsi heuristik khusus notebook; lihat catatan implementasi di bawah |
| `albumentations` | Dependensi dan instalasi Colab dideklarasikan; tidak digunakan oleh fungsi augmentasi aktif | Augmentasi yang berjalan saat ini ditulis manual dengan OpenCV dan pembaruan label YOLO |
| `jupyter`, `ipykernel` | Dependensi runtime notebook | Menyediakan antarmuka/kernel untuk menjalankan `main.ipynb`; bukan bagian inferensi model |
| `google.colab.drive`, `gdown` | Opsional, hanya jalur Colab | Mount Google Drive dan membantu mengambil arsip dataset; `google.colab` berasal dari runtime Colab dan `gdown` dipasang pada jalur Colab |
| Roboflow | Layanan eksternal, langkah manual | Anotasi bounding box dan ekspor dataset format YOLO; bukan dependensi Python yang terhubung otomatis |

### 10.6 Catatan Kesesuaian Desain dan Kode Saat Ini

Catatan berikut mendeskripsikan kode yang ada agar hasil eksperimen tidak disalahartikan sebagai fitur yang sudah sepenuhnya memenuhi seluruh persyaratan:

1. **Pembagian sesi:** notebook membentuk sesi dari pola nama file/timestamp, lalu `split_groups_balanced` menempatkan grup berdasarkan jumlah citra ke target rasio 70/20/10. `GroupShuffleSplit` hanya diimpor dan tidak menjadi algoritme pembagi aktif. Pembagian ini merupakan pendekatan heuristik per kelas, bukan jaminan rasio tepat atau stratifikasi metadata kondisi. **Tindakan v1.1:** tambahkan pemeriksaan otomatis bahwa tidak ada `plant_id`/`session_id` di lebih dari satu subset, dan bahwa *testing set* memuat semua kategori kondisi (7.3). **Status v1.3:** jendela sesi dan grup video dapat diatur (`SESSION_WINDOW_MINUTES`, `VIDEO_FRAMES_PER_GROUP`); satu video menjadi satu kelompok; verifikasi otomatis di sel 4.1.
2. **Penggunaan test set:** bagian evaluasi memanggil evaluasi test untuk setiap seed dan memilih seed terbaik menggunakan `mAP50_95` test; bagian confusion matrix kemudian mengevaluasi test lagi. Analisis kondisi dan error juga membaca test. Ini tidak sesuai aturan metodologi "test hanya sekali dan tidak untuk pemilihan model" pada FR-10. Untuk hasil penelitian final, pemilihan konfigurasi/seed semestinya dilakukan dari validation set dan test dikunci untuk evaluasi final. **Tindakan v1.1 (wajib):** pilih seed/konfigurasi berdasarkan *validation set*; evaluasi *testing set* hanya sekali pada konfigurasi final. Ini sejalan dengan semangat catatan KTA tentang kebocoran data. **Status v1.3:** diperbaiki; seed dipilih dari *validation set* (sel 9.3). Evaluasi test per seed hanya untuk pelaporan *mean ± std*, dan evaluasi test final tetap sekali.
3. **Metrik per kondisi:** fungsi pada bagian 11 menggunakan jumlah ground-truth dan prediksi serta `min(n_gt, n_pred)` untuk estimasi TP/FP/FN per citra; implementasi yang terlihat tidak memasangkan box menggunakan IoU dan kelas seperti evaluator deteksi standar. Karena itu tabel kondisi saat ini merupakan estimasi kasar, bukan pengganti metrik evaluasi deteksi per kondisi yang terverifikasi. **Tindakan v1.1:** buat subset *testing set* per kondisi (berkas daftar citra dan `data.yaml` terpisah), lalu jalankan `model.val` pada tiap subset agar pencocokan IoU dan kelas standar. **Status v1.3:** sel 11b menghitung metrik per kondisi dengan evaluator Ultralytics (IoU); sel 11 lama tetap sebagai estimasi kasar, dan pencocokan nama berkas ekspor Roboflow diperbaiki.
4. **Augmentasi:** implementasi aktif memakai horizontal flip dan perubahan brightness untuk semua kelas, ditambah rotasi 90/180 derajat untuk kelas minoritas. `albumentations` belum dipakai. Pastikan rotasi sesuai karakteristik orientasi data dan koordinat label tetap valid. **Status v1.3:** kelas minoritas dipilih otomatis; rotasi 90/180 derajat untuk kelas minoritas dipertahankan (periksa kesesuaian orientasi tanaman).
5. **Penamaan keluaran:** `reports/` dan `runs/` dibuat oleh notebook. Sebagian artefak hanya muncul setelah bagian notebook terkait berhasil dijalankan; keberadaan direktori saja tidak berarti laporan atau bobot model sudah tersedia.

---

## 11. Pipeline dan Tahapan Kerja

| No | Tahap | Keluaran | Persyaratan | Bagian `main.ipynb` |
|----|-------|----------|-------------|---------------------|
| 1 | Pengumpulan data empiris (wawancara, observasi, pemotretan) dan validasi jenis oleh ahli | `raw_dataset/`, catatan wawancara, berita acara validasi | FR-01, FR-17 | 2 (pemindaian) |
| 2 | Pembersihan data | Dataset bersih + `reports/cleaning_log.csv` | FR-02 | 3 |
| 3 | Pra-pemrosesan dan anotasi | Citra 640 x 640 + label YOLO | FR-03, FR-04 | 5 dan 6 (anotasi manual) |
| 4 | Pembagian dataset anti-leakage | Kolom `split` di `metadata.csv` | FR-05 | 4 |
| 5 | Penyusunan dataset dan konfigurasi | `dataset/`, `data.yaml` | FR-07 | 7 |
| 6 | Augmentasi dan penanganan ketimpangan kelas | Data latih teraugmentasi | FR-06 | 8 |
| 7 | Pelatihan from scratch dan penyetelan | `best.pt`, kurva pelatihan | FR-08, FR-09, FR-14 | 9 |
| 8 | Evaluasi pada data uji | Tabel metrik, confusion matrix | FR-10 | 10 |
| 9 | Analisis per kondisi lingkungan | `reports/condition_analysis.csv` (estimasi), `reports/condition_analysis_iou.csv` (resmi) | FR-11 | 11 dan 11b |
| 10 | Analisis kesalahan | Pasangan tertukar, galeri error | FR-12 | 12 |
| 11 | Inferensi dan visualisasi | Contoh prediksi | FR-13 | 13 |
| 12 **[D3]** | Ekspor TFLite, prototipe Android, dan pengujian aplikasi | APK prototipe, hasil *black-box*, FPS | FR-19 s.d. FR-21 | 14 dan `android/` |
| 13 | Penulisan skripsi dan revisi | Naskah skripsi | | |

---

## 12. Lingkungan Teknis

| Komponen | Spesifikasi |
|----------|-------------|
| Bahasa | Python 3.10+ |
| Pustaka utama | `ultralytics`, `torch`, `opencv-python`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `Pillow`, `pyyaml`, `tqdm` |
| Antarmuka eksekusi | Jupyter Notebook / JupyterLab / VS Code / Google Colab (menjalankan `main.ipynb`) |
| Anotasi | Roboflow |
| Perangkat keras | GPU NVIDIA (disarankan VRAM ≥ 8 GB) atau Google Colab/Kaggle |
| Reproduktibilitas | Catat versi pustaka (`requirements.txt`), seed, dan konfigurasi tiap eksperimen |
| Android **[D3]** | Android Studio, Kotlin, CameraX, TensorFlow Lite; minimal 1 perangkat Android fisik untuk pengujian |

---

## 13. Risiko dan Mitigasi

| Risiko | Dampak | Mitigasi |
|--------|--------|----------|
| Pelatihan dari awal pada data terbatas menghasilkan akurasi rendah / *overfitting* | Target metrik tidak tercapai | Augmentasi, *early stopping*, model kecil (`n`), epoch cukup banyak; hasil tetap dianalisis; opsi pembanding *pretrained* bila disetujui (FR-15) |
| Ketimpangan kelas (822 hingga 1.908 citra mentah, rasio ±2,3 kali) | Bias ke kelas mayoritas | Batas maksimal 500 citra asli/kelas (5.1), augmentasi minoritas, evaluasi per kelas, pantau *recall* kelas terkecil |
| *Data leakage* dari foto berurutan nyaris identik | Metrik terlalu optimistis | Pembagian per sesi/tanaman, *difference hash*, pembagian sebelum augmentasi |
| Kemiripan morfologi antar *Neoregelia* | Banyak salah kelas | Analisis confusion matrix, tambah variasi sudut dan data kelas bermasalah |
| Beban anotasi manual besar (±6.000 citra mentah) | Jadwal molor | Batasi 300-500/kelas (sisa ±2.000-2.450 citra), pedoman anotasi jelas, pelabelan semi-otomatis bila diizinkan, dan tetap diverifikasi manual |
| Kelas "Tidak Terdefinisi" heterogen | Model sulit mempelajari kelas ini | Putuskan D1 lebih awal; pertimbangkan Opsi B (*background*) |
| Label atau anotasi lama untuk kelas *Fireball* (ID 1) tidak sesuai dengan kelas baru *Neoregelia johannis* | Label tertukar jika dipakai ulang | Anotasi ulang kelas ini; jangan impor label lama; sel 7.1 menolak nama kelas Fireball |
| Nama umum berbeda antar pedagang/ahli | Pengguna bingung memilih nama | Model memakai nama latin; nama umum hanya keterangan tampilan dan dapat diubah di `COMMON_NAMES` |
| Keterbatasan GPU | Pelatihan lama | Colab/Kaggle, `imgsz`/`batch` disesuaikan, model `n` |
| Generalisasi hanya satu lokasi | Klaim terlalu luas | Cantumkan batasan secara eksplisit di skripsi |
| Tanaman per kelas sedikit (model menghafal tanaman, bukan jenis) | Metrik test tidak mewakili | Minimal 8-10 `plant_id`/kelas, pembagian per tanaman, tulis sebagai keterbatasan bila kurang |
| Latar berkorelasi dengan kelas (*shortcut learning*) | Model mengenali latar, bukan tanaman | Komposisi latar seragam antar kelas, cek tabel silang `class` × `background` |
| Frame video terlalu mirip (30-40% terbuang) | Jumlah efektif lebih kecil dari perkiraan | Ambil frame jarang, porsi video ≤ ±40%, tambah foto dari sesi lain |
| Skala tumpang tindih berbasis kotak melebihkan tutupan | Kategori tidak akurat | Pemeriksaan manual 30 citra, ambang disepakati dengan pembimbing |
| **[D3]** Pembimbing menolak aplikasi Android | Pekerjaan sia-sia | Konsultasi dulu; butir [D3] mudah dihapus tanpa mengubah inti skripsi |
| **[D3]** Waktu pengembangan Android (3-5 minggu) dan FPS rendah | Jadwal molor | Mulai dari prototipe sederhana, `yolov8n`, turunkan `imgsz`, prioritaskan kualitas dataset dan evaluasi |

---

## 14. Sinkronisasi Dokumen Proposal

Proposal pengajuan judul (ditandatangani 2 November 2026) perlu direvisi agar selaras dengan keputusan terbaru dan Lembar Catatan KTA (25 November 2026). Karena KTA memberi ACC pada versi 2 November, konsultasikan perubahan kelas dan metode pelatihan dengan pembimbing sebelum menyerahkan revisi.

| Bagian Proposal | Isi Saat Ini | Revisi yang Diperlukan |
|-----------------|--------------|------------------------|
| D. Batasan Objek | 4 jenis: *Aechmea fasciata* (Ekor Naga), *N. carolinae* 'Tricolor', *N. punctatissima* (Tokek), *N.* 'Fireball' (Merah) | 4 jenis: *Neoregelia punctatissima* (Polkadot), *Neoregelia johannis* (Hijau), *Vriesea carinata* (Ekor Naga), *Neoregelia carolinae* (Tricolor). Tulis nama latin sebagai nama utama dan nama pedagang/botani sebagai keterangan; ganti *Aechmea fasciata* dan *Fireball*; tentukan perlakuan "Tidak Terdefinisi" (D1) |
| D. Batasan Objek (tabel nama) | Tidak ada tabel nama | Tambahkan tabel nama latin dan nama umum (bagian 5) pada proposal dan skripsi |
| E. Landasan Teori | Menjelaskan *transfer learning* dan bobot pralatih Ultralytics | Hapus; ganti dengan penjelasan pelatihan dari awal dan alasan pemilihannya |
| F. Tujuan Khusus (c) | "...hyperparameter tuning ... menggunakan metode *transfer learning*" | Ubah menjadi pelatihan YOLOv8 dari awal |
| G. Kebaruan | Tidak menyebut pelatihan from scratch | Opsional: tambahkan aspek ini |
| H. Metodologi (poin 4) | Bobot awal pralatih Ultralytics (Zhuang et al., 2021) | Ubah menjadi inisialisasi bobot acak |
| I. Daftar Pustaka | Zhuang et al. (2021) dan rujukan bobot pralatih | Hapus atau pindahkan bila tidak lagi dipakai |
| Rasio data | 70/20/10 | Sudah konsisten; tegaskan dilakukan pada citra asli sebelum augmentasi |
| Rumusan Masalah | 3 rumusan | Tidak diubah |
| A. Judul | Klasifikasi Jenis Tanaman Bromelia Menggunakan Algoritma You Only Look Once (YOLO) | Deteksi dan Klasifikasi Jenis Tanaman Bromelia Menggunakan Algoritma You Only Look Once (YOLOv8), sesuai judul yang disetujui |
| D. Batasan Data | Tidak menyebut jumlah citra | Tambah: ±400 (rentang 300-500) citra asli bersih per kelas sebelum augmentasi |
| D. Batasan Teknis | Tidak menyebut platform | **[D3]** Platform prototipe terbatas pada Android dengan inferensi *on-device* |
| D. Batasan Luaran (poin 6) | Berhenti pada pelatihan dan evaluasi; aplikasi tidak termasuk | **[D3]** Luaran: model dan prototipe Android deteksi jenis; stok, harga, dan inventarisasi lengkap tidak termasuk |
| F. Tujuan Khusus (b) | Pra-pemrosesan, anotasi, augmentasi | Pembagian dataset pada citra asli, augmentasi hanya pada *training set* |
| F. Tujuan Khusus (e) | Tumpang tindih tanpa skala | Tambah: berdasarkan skala kuantitatif |
| F. Tujuan Khusus (f) | Tidak ada | **[D3]** Implementasi model terbaik ke prototipe Android |
| H. Metodologi poin 1 | Observasi dan pemotretan | Tambah target jumlah citra dan validasi jenis oleh pengelola/ahli |
| H. Metodologi poin 2 dan 3 | Augmentasi disebut di Roboflow; pembagian per kelas | Pembagian pada citra asli sebelum augmentasi; augmentasi hanya *training set* (dilakukan di notebook); *validation* dan *testing* tidak diaugmentasi |
| H. Metodologi poin 6 | Pengelompokan per tumpang tindih tanpa definisi | Tambah skala: rendah (< 20%), sedang (20-50%), tinggi (> 50%) dari persentase area tertutup |
| H. Metodologi poin 7 | Tidak ada | **[D3]** Implementasi prototipe Android (TFLite, Kotlin, CameraX, *Prototyping*) dan pengujian aplikasi |
| J. Validasi | Tanda tangan pembimbing dan kaprodi | Lampirkan bukti validasi jenis oleh pengelola/ahli |

---

## 15. Rencana Waktu (Indikatif)

| Minggu | Kegiatan |
|--------|----------|
| 1 | Finalisasi keputusan D1-D3 bersama pembimbing, revisi proposal sesuai KTA, pedoman anotasi, jadwal validasi ahli |
| 2 | Pemotretan tambahan (bila kurang tanaman/latar/kondisi), pembersihan data, pembatasan 300-500/kelas, `metadata.csv`, validasi jenis oleh ahli |
| 3-4 | Anotasi *bounding box* |
| 5 | Pembagian dataset, augmentasi, `data.yaml` |
| 6-8 | Pelatihan baseline dan penyetelan hiperparameter |
| 9 | Evaluasi pada *testing set*, multi-seed (bila dipakai) |
| 10 | Analisis per kondisi lingkungan dan analisis kesalahan |
| 11-12 | Penulisan Bab IV-V dan revisi |

> **Jika D3 disetujui:** tambah ±3-5 minggu untuk ekspor TFLite, pengembangan aplikasi, dan pengujian (total ±15-17 minggu). Antarmuka aplikasi dapat mulai dikerjakan paralel saat pelatihan (minggu 6-8).

---

## 16. Definition of Done

- [ ] Dataset bersih, teranotasi, dan terbagi 70/20/10 tanpa kebocoran antar subset.
- [ ] Model dilatih dari awal tanpa bobot pralatih; konfigurasi terdokumentasi.
- [ ] Seluruh metrik FR-10 dilaporkan pada *testing set*, agregat dan per kelas.
- [ ] Analisis per kondisi lingkungan dan analisis kesalahan selesai.
- [ ] Proposal dan README sinkron dengan PRD (tanpa *transfer learning*).
- [ ] `main.ipynb` dapat dijalankan berurutan dari awal sampai akhir dan menghasilkan seluruh keluaran pada bagian 10.1.
- [ ] Kode, `data.yaml`, `best.pt`, dan `requirements.txt` tersimpan di repositori yang dapat direproduksi.
- [ ] Naskah skripsi menjawab ketiga rumusan masalah.
- [ ] Citra asli bersih 300-500 per kelas (sebelum augmentasi) dan log pembersihan per alasan tersimpan.
- [ ] Setiap kelas memiliki ≥ 8-10 `plant_id` (atau keterbatasannya ditulis) dan latar tidak berkorelasi dengan kelas.
- [ ] Bukti validasi jenis oleh pengelola/ahli tersimpan di `docs/validasi_ahli/` dan dilampirkan.
- [ ] `overlap_pct` dihitung otomatis dengan skala 20%/50% yang disepakati pembimbing.
- [ ] Pemilihan model memakai *validation set*; *testing set* dievaluasi sekali pada konfigurasi final.
- [ ] Revisi proposal sesuai bagian 14 telah diserahkan dan disetujui.
- [ ] Nama kelas memakai nama latin di kode, `data.yaml`, dan laporan; nama umum tampil sebagai keterangan (FR-22); label lama *Fireball* tidak terpakai.
- [ ] Tabel nama latin dan nama umum (bagian 5) divalidasi pengelola/ahli dan dilampirkan pada proposal/skripsi.
- [ ] **[D3]** Prototipe Android berjalan di perangkat nyata; hasil *black-box*, FPS, dan waktu inferensi terdokumentasi.

---

## 17. Daftar Pustaka Rujukan Utama

- Padilla, R., Passos, W. L., Dias, T. L. B., Netto, S. L., & da Silva, E. A. B. (2021). A comparative analysis of object detection metrics with a companion open-source toolkit. *Electronics, 10*(3), 279.
- Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). You only look once: Unified, real-time object detection. *CVPR*, 779-788.
- Terven, J., Córdova-Esparza, D. M., & Romero-González, J. A. (2023). A comprehensive review of YOLO architectures in computer vision: From YOLOv1 to YOLOv8 and YOLO-NAS. *Machine Learning and Knowledge Extraction, 5*(4), 1680-1716.
- Jocher, G., Chaurasia, A., & Qiu, J. (2023). *YOLO by Ultralytics* (Version 8.0.0). GitHub. https://github.com/ultralytics/ultralytics
- Wei, X.-S., et al. (2022). Fine-grained image analysis with deep learning: A survey. *IEEE TPAMI, 44*(12), 8927-8948.
- Lin, T.-Y., et al. (2017). Feature pyramid networks for object detection. *CVPR*, 2117-2125.
- Liu, S., et al. (2018). Path aggregation network for instance segmentation. *CVPR*, 8759-8768.
- Shorten, C., & Khoshgoftaar, T. M. (2019). A survey on image data augmentation for deep learning. *Journal of Big Data, 6*(1), 60.
- Joseph, V. R. (2022). Optimal ratio for data splitting. *Statistical Analysis and Data Mining, 15*(4), 531-538.
- **[D3]** Dokumentasi ekspor model Ultralytics (docs.ultralytics.com, bagian Export) untuk ekspor TFLite.

> Zhuang et al. (2021) dan rujukan bobot pralatih Ultralytics dihapus dari daftar utama karena penelitian ini tidak memakai *transfer learning*. Jocher et al. (2023) tetap dirujuk sebagai sumber implementasi *framework*, bukan bobot pralatih. Bila D2 diputuskan memakai *transfer learning*, kembalikan Zhuang et al. (2021).


---

## 18. Ringkasan Semua Pembahasan dan Keputusan

Bagian ini merangkum semua hal yang sudah kita bahas, dalam urutan topik, supaya satu dokumen ini cukup sebagai pegangan.

| Topik | Keputusan atau saran | Alasan |
|---|---|---|
| **Judul** | Judul yang disetujui: *Deteksi dan Klasifikasi Jenis Tanaman Bromelia Menggunakan Algoritma You Only Look Once (YOLOv8)*. Varian "Berbasis Android" hanya bila pembimbing menginginkan. | Sesuai catatan KTA 2 (YOLO adalah deteksi objek), dan YOLOv8 konsisten dengan isi proposal. |
| **Catatan KTA 1 dan 2** | Empat revisi wajib: bagi dataset pada citra asli sebelum augmentasi; tetapkan 300-500 citra asli per kelas; skala kuantitatif tumpang tindih; validasi jenis oleh ahli. | Ditandatangani 25 November 2026. Semuanya sudah dimasukkan ke PRD dan notebook. |
| **Aplikasi Android** | Model dibuat dan dievaluasi **dulu**. Android adalah tahap lanjutan: model diekspor ke TFLite, lalu aplikasi dibuat dan dipakai untuk pengujian lapangan. Perlu persetujuan pembimbing karena Batasan Luaran proposal saat ini menyatakan aplikasi tidak termasuk. | Inti skripsi tetap model dan evaluasinya. Aplikasi hanya prototipe pendukung. Bila ditolak, butir [D3] dihapus dan skripsi tetap utuh. |
| **Jumlah citra** | Citra asli bersih per kelas: minimal 300, target ±400, maksimal 500. Foto mentah yang diambil: ±500-540 per kelas. | KTA meminta jumlah realistis. Kelebihan data justru menambah beban anotasi dan ketimpangan kelas. |
| **Citra terbuang saat cleaning** | Perkiraan 15-25%; untuk frame video 30-40%. Catat per alasan sebagai bukti proses. | Foto buram, duplikat, gelap, terpotong, jenis meragukan. |
| **Latar belakang saat memotret** | Variatif dan natural: ±60% persemaian asli, ±25% tumpang tindih (rendah/sedang/tinggi), ±15% latar sederhana. Latar tidak boleh berkorelasi dengan kelas. Jangan hapus atau edit latar. Tanpa orang atau wajah. | Penelitian menguji kondisi persemaian nyata. Latar yang berkorelasi dengan kelas membuat model belajar latar, bukan tanaman. |
| **Jumlah tanaman per kelas** | Minimal 8-10 tanaman berbeda per kelas (ideal 12), ±35-40 foto per tanaman. | Satu tanaman difoto berkali-kali hanya menghasilkan satu "individu"; model akan menghafal tanaman. |
| **Video (contoh Bromelia Ekor Naga)** | Format video valid sebagai sumber data, tetapi satu video berisi satu tanaman, jadi: ambil 1 frame tiap 0,5 detik, satu video = satu kelompok pembagian, porsi video ≤ ±40% per kelas, dan lengkapi dengan foto banyak sesi. Latar polos hanya sebagian kecil data. | Frame dari satu video hampir kembar; jika terpecah ke train dan test, akurasi palsu. |
| **Dataset di internet** | Tidak ada dataset siap pakai untuk empat jenis target. Yang ada hanya proyek kecil di Roboflow Universe (mis. *Aechmea fasciata*) dan foto iNaturalist/EOL tanpa anotasi dengan lisensi beragam. Data internet hanya boleh jadi tambahan di *training set* (dengan sumber dan lisensi tercatat), bukan data utama. | Novelty penelitian adalah dataset primer dari Adenium Landscape; jenis hibrida/kultivar sering salah label di sumber umum; evaluasi harus mewakili kondisi lokasi. |
| **Perubahan dataset terbaru (28 Nov 2026)** | 6.065 citra mentah dalam 5 folder: *N. carolinae* (Tricolor) 1.908, *N. punctatissima* (Polkadot) 822, *N. johannis* (Hijau) 1.190, *Vriesea carinata* (Ekor Naga) 1.619, Tidak Terdefinisi 526. Folder lama *Fireball* tidak lagi dipakai. | Semua kelas sudah di atas 300-500, jadi masalahnya kelebihan dan ketimpangan (rasio terbesar:terkecil ±2,3 kali). Dibatasi maksimal 500 per kelas. |
| **Penamaan kelas (D4, selesai)** | Peneliti mengonfirmasi: *Neoregelia johannis* = Hijau; *Neoregelia punctatissima* = Polkadot; *Vriesea carinata* = Ekor Naga; *Neoregelia carolinae* = Tricolor. Seluruh dokumen dan kode memakai nama latin dengan nama pedagang/botani sebagai keterangan, dan model/aplikasi menampilkan keduanya. | Nama latin baku untuk ilmiah; nama umum memudahkan pegawai. Validasi ahli tetap dilakukan (7.6). |
| **Tampilan nama ganda** | Model dilatih dengan nama latin; hasil ditampilkan berdua, mis. *Neoregelia johannis (Hijau)*, lewat `COMMON_NAMES`, `labels_display.txt`, dan `species_info.json`. Sel 7.1 dan keyword folder mengenali kedua jenis nama. | Peneliti ingin model dan aplikasi dapat dipahami lewat nama latin maupun nama pedagang/botani Indonesia. |
| **Nama jenis Ekor Naga** | Dikonfirmasi peneliti: Ekor Naga = *Vriesea carinata* (bukan *Aechmea fasciata* seperti pada proposal awal). Proposal harus diperbarui. | Di video, daun hijau polos dengan bunga merah pipih sesuai *Vriesea*, bukan *Aechmea fasciata* yang berdaun keperakan bergaris. |
| **Kelas "Tidak Terdefinisi" (D1)** | Default Opsi A (kelas ke-5). Saran: pertimbangkan Opsi B (citra *background* tanpa label) karena kelas heterogen tidak bisa divalidasi ahli sebagai satu jenis. | Mudah diganti dengan satu flag `UNDEFINED_AS_CLASS`. |
| **Pelatihan dari awal vs transfer learning (D2)** | Dipertahankan dari awal sesuai keputusan Anda. Proposal ACC masih menyebut *transfer learning*, jadi sinkronkan dokumen. Pembanding *pretrained* opsional. | Dengan 300-500 citra per kelas, dari awal berisiko akurasi rendah; pembanding membantu argumen ilmiah. |
| **Augmentasi** | Offline di notebook, hanya pada data train, setelah pembagian. Augmentasi bawaan Ultralytics juga hanya berlaku pada train. | Memenuhi catatan KTA tentang kebocoran data. |
| **Skala tumpang tindih** | Rendah < 20%, sedang 20-50%, tinggi > 50%, dihitung otomatis dari kotak label (rumus di 7.5). Ambang disepakati dengan pembimbing. | KTA meminta skala kuantitatif; kotak persegi cenderung melebihkan tutupan, jadi perlu pemeriksaan manual 30 citra. |
| **Audit `main.ipynb` (6 temuan)** | (1) satu video bisa terpecah ke beberapa subset karena batch 15 frame; (2) class ID Roboflow bisa tertukar tanpa error; (3) seed terbaik dipilih dari test; (4) analisis per kondisi tidak menemukan citra karena nama berkas Roboflow berbeda; (5) penyaring blur membuang 51% data karena diukur di resolusi asli; (6) `path: ./dataset` berisiko tidak terbaca Ultralytics. | Sudah diperbaiki sebagai sel tambahan atau patch kecil bertanda `[v1.3]`; perilaku lama dapat dipulihkan lewat parameter. |
| **Yang tidak boleh diubah di notebook** | Pelatihan from scratch, 5 kelas, augmentasi offline setelah pembagian, alur Roboflow (`prepared_640` ke `annotated_export`), `data.yaml` relatif, parameter lama, dan blok Colab. | Keputusan Anda sebelumnya. Pengecualian: nama kelas ID 0-3 diperbarui ke nama latin sesuai D4 (ID 1 kini *Neoregelia johannis*). |

---

## 19. Alur Program dan Langkah-Langkah Pembuatan

### 19.1 Alur besar

```
 [Foto/Video Lapangan]
        │  (manual)
        ▼
 raw_dataset/<kelas>/ ──► 2. Ekstraksi frame video (0,5 detik)
        │
        ▼
 3. Pembersihan (corrupt, MD5, blur, near-duplicate, gelap/terang, ukuran) ──► reports/cleaning_*.csv
        │
        ▼
 4. session_id (tanaman/sesi/video) ► pilih ≤500/kelas ► bagi 70/20/10 PER KELOMPOK (sebelum augmentasi)
        │
        ▼
 5. Letterbox 640×640 + metadata.csv ──► prepared_640.zip
        │
        ▼
 6. Anotasi bounding box di Roboflow (manual) ──► annotated_export/ (YOLOv8)
        │
        ▼
 7. Impor label ► pemetaan ulang class ID ► validasi label ► overlap_pct otomatis ──► dataset/ + data.yaml
        │
        ▼
 8. Augmentasi offline (HANYA train)
        │
        ▼
 9. Pelatihan YOLOv8n from scratch, 3 seed ► pilih seed dari VALIDATION
        │
        ▼
 10. Evaluasi: val ► test (SEKALI) ► per kondisi (IoU) ► confusion matrix ► analisis kesalahan
        │
        ▼
 11. Inferensi citra baru ──► 12. Ekspor TFLite ──► 13. Aplikasi Android [D3] ──► 14. Pengujian aplikasi
```

### 19.2 Langkah demi langkah

Setiap langkah punya **tujuan**, **yang dikerjakan**, dan **selesai bila**. Bagian bertanda *(manual)* dikerjakan Anda; sisanya dijalankan lewat `main.ipynb`.

**Langkah 0. Persiapan lingkungan**
- Siapkan Google Colab (GPU), Google Drive, dan folder proyek `Klasifikasi_Jenis_Tanaman_Bromelia`.
- Buat `main.ipynb` dari Lampiran B dengan skrip Lampiran C (`python build_notebook.py PRD.md main.ipynb`), lalu letakkan di folder proyek. Jalankan sel setup (1.1, 1.2) lalu sel konfigurasi (1.3 dan 1.3b).
- Pasang dependensi: `ultralytics`, `opencv-python`, `numpy`, `pandas`, `Pillow`, `PyYAML`, `matplotlib`, `seaborn`, `scikit-learn`, `imagehash`, `tqdm`.
- *Selesai bila:* sel konfigurasi mencetak jumlah kelas dan tidak ada folder yang tidak terpetakan (folder lama seperti Fireball akan tampil sebagai tidak terpetakan dan sengaja diabaikan).

**Langkah 1. Pengumpulan data *(manual)***
- Ambil ±500-540 foto mentah per kelas, minimal 8-10 tanaman berbeda per kelas, pagi dan siang, pada 2-3 hari berbeda.
- Variasikan sudut (atas, samping, miring ±45°), jarak (dekat, sedang, jauh), pencahayaan (terang, teduh, sebagian bayangan). Komposisi latar ±60/25/15 (7.1).
- Wawancara pengelola dan observasi lokasi untuk memetakan jenis; minta validasi jenis tertulis (7.6).
- Taruh berkas di `raw_dataset/<nama folder kelas>/`. Beri nama frame video `namavideo_0001.jpg` (otomatis lewat sel ekstraksi).
- *Selesai bila:* tiap kelas punya foto dari banyak tanaman dan sesi, dan daftar tanaman per kelas sudah ditandatangani pengelola.

**Langkah 2. Ekstraksi video dan pemindaian**
- Sel ekstraksi mengambil 1 frame tiap 0,5 detik dari video; sel pemindaian menghitung berkas per kelas.
- *Selesai bila:* jumlah berkas per kelas tercetak dan sesuai harapan.

**Langkah 3. Pembersihan**
- Urutan: corrupt, MD5 identik, blur (varians Laplacian < 100), near-duplicate (dHash ≤ 5), lalu sel 3.5: terlalu kecil (< 320 px), terlalu gelap (< 40), terlalu terang (> 220).
- Opsi `BLUR_NORMALIZE_SIDE=640` bila terlalu banyak citra terbuang oleh penyaring blur (pada data lama 51%).
- *Selesai bila:* `reports/cleaning_log.csv` dan ringkasan jumlah (mentah, dibuang per alasan, bersih) tersimpan. Simpan angka ini untuk bab metodologi.

**Langkah 4. Pengelompokan, pemilihan, dan pembagian**
- Setiap citra diberi `session_id` (burst HP, jendela waktu 10 menit, nomor berkas, atau satu video satu kelompok).
- Pilih maksimal 500 citra per kelas secara beragam (round-robin antar `session_id`), lalu bagi 70/20/10 **per kelompok**, **sebelum augmentasi**.
- Sel 4.1 memverifikasi: tidak ada sesi atau video lintas subset, tidak ada nama berkas kembar lintas kelas, jumlah per kelas ≥ 300, sesi ≥ 8, dan sebaran pagi/siang pada test.
- *Selesai bila:* sel 4.1 tidak menampilkan peringatan leakage, dan kelas di bawah 300 sudah ditindaklanjuti (tambah sesi).
- **Penting:** bila anotasi sudah berjalan pada `prepared_640` lama, jangan jalankan ulang langkah 3-5 dengan data atau parameter berbeda. Untuk membekukan: `RUN_SELECTION=False`, `SESSION_WINDOW_MINUTES=1`, `VIDEO_FRAMES_PER_GROUP=15`.

**Langkah 5. Pra-pemrosesan dan metadata**
- Letterbox 640×640 (padding abu-abu 114) ke `prepared_640/{train,val,test}/<kelas>/`, tulis `metadata.csv`, buat `prepared_640.zip`.
- *Selesai bila:* `prepared_640.zip` dan `metadata.csv` ada. Kolom `view`, `background`, `plant_id`, `validated` diisi manual.

**Langkah 6. Anotasi di Roboflow *(manual)***
1. Buat proyek *Object Detection* dan unggah `prepared_640` dengan pembagian train/valid/test dipertahankan (jangan diacak ulang).
2. Buat kelas dengan nama sesuai notebook. Urutan kelas boleh berbeda karena sel 7.1 memetakan ulang berdasarkan nama.
3. Beri satu kotak per tanaman yang terlihat jelas, termasuk yang tumpang tindih. Objek terpotong > 50% atau tertutup berat boleh diabaikan sesuai pedoman anotasi. Tinjau acak ≥ 10% anotasi.
4. Hasilkan versi **tanpa preprocessing dan tanpa augmentasi**, ekspor format **YOLOv8**, ekstrak ke `annotated_export/`.
- Tips mempercepat: anotasi manual ±100-150 citra per kelas, latih model awal, lalu pakai fungsi `prelabel()` untuk label awal dan **koreksi semuanya manual**.
- *Selesai bila:* semua citra di tiga split berlabel.

**Langkah 7. Impor label dan validasi**
- Isi `ROBOFLOW_EXPORT_DIR`, jalankan sel 7 (salin ke `dataset/`), 7.1 (pemetaan ulang class ID berdasarkan nama kelas), `data.yaml`, 7.3 (pra-pemeriksaan Ultralytics), dan 7.4 (validasi label serta `overlap_pct`).
- Skala tumpang tindih: untuk tiap kotak *i*, `o_i = max_j luas(i∩j)/luas(i)`; `overlap_pct = max_i o_i`; rendah < 20%, sedang 20-50%, tinggi > 50%.
- *Selesai bila:* tidak ada label bermasalah, pemetaan kelas tercetak benar, dan `metadata.csv` memuat `overlap_pct`. Periksa manual ≥ 30 citra acak untuk kewajaran skala.

**Langkah 8. Augmentasi offline (hanya train)**
- Rotasi 90/180, flip horizontal, perubahan kecerahan, dengan pembaruan label; kelas minoritas dipilih otomatis dan diperbanyak.
- *Selesai bila:* berkas `_aug_` hanya ada di `train`, bukan `val` atau `test`.

**Langkah 9. Pelatihan**
1. Uji cepat: `EPOCHS = 2`, `RUN_TRAIN = True`, pastikan tidak ada error.
2. Pelatihan penuh: YOLOv8n dari awal, `imgsz=640`, `epochs=300`, `patience=50`, `batch=16`, seed 42, 123, 2024. Lama bergantung GPU dan jumlah citra.
3. Sel 9.3: hitung metrik **validation** tiap seed, pilih `BEST_SEED_BY_VAL`.
- Opsional (D2): `RUN_PRETRAINED_COMPARISON=True` untuk pembanding *transfer learning*.
- *Selesai bila:* `reports/validation_metrics.csv` ada dan `BEST_SEED_BY_VAL` terisi.

**Langkah 10. Evaluasi dan analisis**
1. `RUN_EVAL_VAL=True`: periksa validasi.
2. Evaluasi **test sekali** pada model final (Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95, per kelas, mean ± std lintas seed, confusion matrix). Setelah berjalan, test dikunci.
3. Sel 11b: evaluasi per kondisi (pagi/siang, rendah/sedang/tinggi, sudut) dengan evaluator Ultralytics (IoU). Subset < 20 citra ditandai eksploratori.
4. Analisis kesalahan: pasangan kelas tertukar, citra tanpa deteksi, *false positive*, galeri citra salah.
- *Selesai bila:* semua berkas di `reports/` (bagian 9.x) terisi dan rumusan masalah 2 dan 3 terjawab.

**Langkah 11. Inferensi citra baru**
- Isi daftar citra contoh dan jalankan sel inferensi untuk menyimpan `inference_samples.png` (bukti demo di skripsi).

**Langkah 12. Ekspor TFLite [D3]**
- `RUN_EXPORT_TFLITE=True` (jalankan di Colab/Linux). Hasil: `export_android/*.tflite` dan `labels.txt`.
- Uji kesamaan kelas teratas `.pt` vs `.tflite` pada 30 citra val; bila < ~95%, ulangi dengan `half=False`. Bila FPS rendah nanti, turunkan `imgsz` ke 416/320.
- *Selesai bila:* `.tflite` dan `labels.txt` ada dan kesamaan ≥ ~95%.

**Langkah 13. Aplikasi Android [D3]**
- Teknologi: Kotlin, Android Studio, CameraX, TensorFlow Lite/LiteRT, inferensi *on-device*. Izin hanya `CAMERA`, tanpa `INTERNET`.
- Layar: kamera real-time (kotak, nama jenis, skor), galeri, info jenis (nama latin dan nama umum dari `species_info.json`; fakta botani lain diisi peneliti), pengaturan (ambang confidence 0,25 dan IoU NMS 0,45), benchmark (waktu pra-proses, inferensi, pasca-proses, FPS, ekspor CSV).
- Alur inferensi yang wajib sama dengan pelatihan:
  1. Ambil frame, putar sesuai rotasi, ubah ke RGB.
  2. Letterbox ke `imgsz×imgsz`, padding 114.
  3. Normalisasi `/255`, tensor `float32` NHWC `[1,H,W,3]` (H, W dibaca dari tensor input).
  4. Jalankan model; baca bentuk output dari tensor, tangani `[1,4+nc,N]` dan `[1,N,4+nc]`.
  5. Dekode: YOLOv8 tidak punya skor objectness, skor = nilai kelas maksimum; bila koordinat ≤ ~1,5 anggap ternormalisasi.
  6. Filter confidence, NMS per kelas (IoU 0,45), maksimum 20 deteksi.
  7. Kembalikan ke koordinat gambar asli (balik letterbox), gambar overlay.
- Struktur kode: `ml/Letterbox.kt`, `ml/YoloTfliteDetector.kt`, `ml/Nms.kt`, `ml/LabelLoader.kt`, `camera/FrameAnalyzer.kt`, `ui/*Screen.kt`, `data/Detection.kt`.
- *Selesai bila:* aplikasi terpasang di HP fisik dan mendeteksi di kamera dan galeri.

**Langkah 14. Pengujian aplikasi [D3]**
- Uji unit (letterbox, pembalikan koordinat, dekode, NMS, pembaca label); *black-box testing* BB-01 sampai BB-09 (izin kamera, satu jenis, banyak tanaman, tanpa objek, galeri, ubah ambang, rotasi layar, benchmark 60 detik); FPS dan waktu inferensi pada ≥ 1-2 HP (catat tipe, RAM, versi Android); kuesioner SUS opsional untuk pegawai persemaian.
- *Selesai bila:* tabel black-box terisi, FPS/latensi tercatat, dan hasil dibandingkan dengan target (9.4 dan 9.5).

**Langkah 15. Bahan penulisan skripsi**
| Keluaran | Dipakai untuk |
|---|---|
| `cleaning_summary.csv`, `split_summary.csv`, skala 7.5, `metadata.csv` | Bab III Metodologi (pengumpulan dan pra-pemrosesan data) |
| `validation_metrics.csv`, `test_overall.csv`, `test_per_class.csv`, confusion matrix | Bab IV: rumusan masalah 1 dan 2 |
| `condition_analysis_iou.csv` | Bab IV: rumusan masalah 3 |
| `confusing_pairs.csv`, `error_gallery.png` | Bab IV: pembahasan kesalahan |
| `inference_samples.png` | Bab IV: demonstrasi |
| Tabel black-box, FPS, SUS | Bab IV: pengujian aplikasi [D3] |
| `run_info.json` | Lampiran: versi pustaka dan konfigurasi (reproduktibilitas) |

### 19.3 Perubahan notebook yang sudah dibuat (ringkas)
Sel baru: 1.3b (parameter tambahan), 3.5 (filter dan pemilihan subset), 4.1 (verifikasi anti-leakage), 7.1 (pemetaan ulang class ID), 7.3 (pra-pemeriksaan Ultralytics), 7.4 (validasi label dan overlap), 9.3 (seed dari validation), 11b (per kondisi dengan IoU), dan bagian 14 (ekspor TFLite). Patch kecil bertanda `[v1.3]` pada sel 1.3, 3.3, 4, 5, 8, 10, 11, 12, 13. Detail dan cara mengembalikan perilaku lama ada di bagian 0.2 dan 10.4.

---

## 20. Panduan Coding dengan Antigravity

### 20.1 Cara pakai
1. Simpan dokumen ini sebagai `PRD.md` di folder proyek. **`main.ipynb` belum ada**: agent membuatnya dari Lampiran B pada Fase 0. Data asli tidak perlu ada di folder Antigravity.
2. Kerjakan **per fase**, tempel prompt di bawah satu per satu. Baca rencana agent sebelum menyetujui eksekusi.
3. Agent tidak punya GPU atau data asli: ia menulis, menguji dengan data tiruan, dan memperbaiki kode. Pelatihan dijalankan di Colab.

### 20.2 Aturan wajib agent
1. Bila `main.ipynb` belum ada, buat **persis** dari Lampiran B memakai skrip Lampiran C tanpa mengubah isi sel. Bila sudah ada, edit, jangan tulis ulang. Hanya sel baru atau patch kecil bertanda `[v1.4]`; ragu = jangan ubah, lapor.
2. Patuhi daftar "yang tidak boleh diubah" (bagian 18, baris terakhir).
3. Test set dikunci: jangan memilih model, seed, atau ambang dari test.
4. Pembagian per kelompok sebelum augmentasi.
5. Jangan mengarang angka, hasil uji, atau nama jenis tanaman di luar yang tercantum pada bagian 5.
6. Jangan menghapus, memindahkan, atau menimpa `raw_dataset/`; jangan mengunggah data ke layanan luar; jangan mengunduh dataset internet sebagai data latih/uji.
7. Uji dengan data tiruan; nyatakan jelas bagian yang tidak bisa diuji (GPU, Ultralytics, data asli, perangkat Android).
8. Setiap perubahan perilaku harus bisa dimatikan lewat satu parameter.
9. Akhiri tiap fase dengan laporan: ringkasan, berkas diubah, sel yang berubah, yang diuji dan belum diuji, temuan, keputusan yang dibutuhkan.

### 20.3 Prompt siap tempel

**Prompt 0 (pembuka, selalu pertama)**
```
Baca PRD.md sampai habis, terutama bagian 18 (pembahasan), 19 (alur dan langkah), 20.2 (aturan wajib), serta Lampiran B dan C (kode notebook).
Ringkas pemahamanmu dalam 10 baris dan sebutkan hal yang ambigu. Jangan mengubah berkas apa pun dulu.
Setelah aku setuju, kerjakan hanya fase yang aku sebut. Bahasa Indonesia. Jangan mengarang angka atau nama
jenis tanaman. Kamu tidak punya data asli atau GPU: pakai data tiruan untuk pengujian.
```

**Prompt Fase 0: membuat main.ipynb dari PRD**
```
Buat main.ipynb dari Lampiran B PRD.md dengan menjalankan skrip pada Lampiran C (simpan sebagai
build_notebook.py): python build_notebook.py PRD.md main.ipynb. Jangan menulis ulang atau "memperbaiki" isi sel.
Setelah selesai: (1) pastikan jumlah sel 48 dan id sel unik, (2) periksa sintaks semua sel kode (abaikan baris
magic "!", pertahankan indentasi), (3) laporkan hasilnya. Jangan menjalankan sel yang butuh GPU, Drive, atau data
asli. Akhiri dengan laporan singkat.
```

**Prompt Fase 1: audit dan uji pipeline data**
```
Kerjakan Langkah 0-8 (bagian 19.2) pada main.ipynb hasil Fase 0. (a) Audit tanpa mengubah: periksa sintaks semua sel
(abaikan baris magic "!", pertahankan indentasi), daftar sel yang menyimpang dari PRD dan potensi bug.
(b) Buat folder tests/ dengan data tiruan dan uji: pembersihan (blur/gelap/duplikat), assign_session_id
dengan parameter lama identik dengan kode asli (SESSION_WINDOW_MINUTES=1, VIDEO_FRAMES_PER_GROUP=15),
satu video satu kelompok pada parameter baru, select_subset tidak melebihi MAX_PER_CLASS, pembagian tanpa
sesi/video lintas split, simulasi ekspor Roboflow dengan urutan kelas terbalik (0 label salah ID),
overlap_pct (satu kotak 0%, terpisah 0%, 50% = sedang, 75% = tinggi), augmentasi hanya di train.
(c) Perbaiki hanya bug nyata dengan patch minimal bertanda [v1.4] dan tambahkan uji untuk tiap bug.
Nama kelas memakai nama latin sesuai bagian 5; jangan ubah CLASS_DEFINITIONS dan COMMON_NAMES kecuali diminta. Akhiri dengan laporan.
```

**Prompt Fase 1b:** tidak diperlukan lagi karena D4 (penamaan kelas) sudah diputuskan dan tercantum di bagian 5.

**Prompt Fase 2: pelatihan dan evaluasi**
```
Kerjakan Langkah 9-11 (bagian 19.2). Tinjau sel 7.3, 9, 9.3, 10, 11b, analisis kesalahan, dan inferensi:
pastikan seed dipilih dari validation, test hanya sekali dengan kunci runs/eval/test_evaluated.json, evaluasi
per kondisi memakai model.val dengan daftar subset, semua flag RUN_* default aman. Kamu tidak bisa melatih:
periksa sintaks dan alur, perbaiki bug dengan patch minimal. Berikan perintah uji cepat (EPOCHS=2) dan daftar
berkas reports/ yang harus muncul setelah aku menjalankannya di Colab. Akhiri dengan laporan.
```

**Prompt Fase 3: aplikasi Android (hanya setelah model ada dan D3 disetujui)**
```
Kerjakan Langkah 12-14 (bagian 19.2): buat proyek Android di folder android/ (Kotlin, CameraX, TFLite
on-device, izin hanya CAMERA). Implementasikan alur inferensi persis seperti Langkah 13 (letterbox 114, /255 RGB,
baca bentuk tensor, dekode tanpa objectness, NMS per kelas IoU 0,45, balik letterbox). Pisahkan logika murni dari
kode Android dan tulis uji unit. Siapkan docs/blackbox_test.md (BB-01 sampai BB-09) dan species_info.json yang berisi nama latin dan nama umum dari bagian 5 (fakta botani lain dikosongkan, jangan mengarang). Model: export_android/*.tflite dan labels.txt (bila belum ada, buat placeholder
dan jelaskan). Bila Android SDK tidak tersedia, jangan klaim build berhasil. Akhiri dengan laporan.
```

**Prompt Fase 4: bahan skripsi (opsional)**
```
Buat skrip yang membaca reports/*.csv dan menghasilkan tabel Markdown siap tempel ke Bab III dan IV sesuai
tabel Langkah 15. Jangan mengisi angka yang belum ada: tulis "belum tersedia". Jangan mengubah isi reports/.
```

---

## Lampiran B. Kode Lengkap `main.ipynb`

Bagian ini adalah **sumber tunggal** notebook. Setiap sel ditandai `<!-- CELL type=... id=... -->` lalu dibungkus pagar 4 backtick. Jangan mengubah penanda dan pagar agar skrip Lampiran C dapat membacanya. Urutan sel di bawah adalah urutan di notebook.

Notebook ini bertipe nbformat 4.5, kernel Python 3, dirancang untuk Google Colab (GPU) maupun lokal. Parameter diubah **hanya** pada sel konfigurasi (Sel 5 dan Sel 6). Peta fungsi tiap bagian ada di bagian 10.1 dan 19.2.

| No | Jenis | ID | Isi (baris pertama) |
|---|---|---|---|
| 1 | markdown | `85aca41b` | # Deteksi dan Klasifikasi Jenis Tanaman Bromelia — YOLOv8 From Scratch |
| 2 | markdown | `v13-001` | --- |
| 3 | code | `9259d1e1` | # === 1.1 Dependensi & Pengecekan GPU === |
| 4 | code | `42f74ac0` | # === 1.2 Salin & Ekstrak raw_dataset.zip dari Google Drive ke Colab === |
| 5 | code | `5c50e216` | # === 1.3 Import Library, Konfigurasi Path & Parameter Global === |
| 6 | code | `v13-005` | # === 1.3b [v1.3] Parameter tambahan & fungsi bantu === |
| 7 | code | `58c7ff4e` | # === 1.4 Ekstraksi Video di raw_dataset ke Gambar === |
| 8 | markdown | `cabd5a5c` | --- |
| 9 | code | `778e16ed` | def get_exif_datetime(img_path): |
| 10 | markdown | `7fc5bfce` | --- |
| 11 | code | `7e0f029c` | cleaning_log = [] |
| 12 | code | `v13-011` | # === 3.5 [v1.3] Filter tambahan & fungsi pemilihan subset (KTA: 300-500 |
| 13 | markdown | `f31a2ff2` | --- |
| 14 | code | `ac169559` | def assign_session_id(row): |
| 15 | code | `v13-014` | # === 4.1 [v1.3] Verifikasi anti-leakage & kecukupan data per kelas === |
| 16 | markdown | `d00bdf99` | --- |
| 17 | code | `7dfcb718` | def letterbox_resize(img, target_size=640): |
| 18 | code | `6d70469f` | # === Simpan prepared_640.zip ke Google Drive untuk Anotasi Roboflow === |
| 19 | markdown | `ed72a8ff` | --- |
| 20 | markdown | `c69c7553` | --- |
| 21 | code | `e7da0228` | # Mapping split Roboflow -> split dataset |
| 22 | code | `v13-021` | # === 7.1 [v1.3] Cek urutan kelas Roboflow & pemetaan ulang class ID === |
| 23 | code | `69721c11` | # Generate data.yaml |
| 24 | code | `v13-023` | # === 7.3 [v1.3] Pra-pemeriksaan dataset untuk Ultralytics === |
| 25 | code | `v13-024` | # === 7.4 [v1.3] Validasi label & skala tumpang tindih otomatis (PRD 7.5 |
| 26 | markdown | `beeda4f8` | --- |
| 27 | code | `bf7a40a2` | def augment_image_and_label(img, labels, aug_type): |
| 28 | markdown | `0c56e1f0` | --- |
| 29 | code | `32794d6a` | from ultralytics import YOLO |
| 30 | code | `57bed163` | # --- Opsional: Hyperparameter Tuning --- |
| 31 | code | `df349510` | # --- Visualisasi kurva pelatihan --- |
| 32 | code | `v13-031` | # === 9.3 [v1.3] Pemilihan seed/model dari VALIDATION set (bukan test) = |
| 33 | markdown | `ba956fe2` | --- |
| 34 | code | `c16dfaa4` | from ultralytics import YOLO |
| 35 | code | `13447063` | # --- Confusion Matrix (Best Seed) --- |
| 36 | markdown | `425cfa15` | --- |
| 37 | code | `f89f8d08` | from ultralytics import YOLO |
| 38 | markdown | `v13-037` | ## 11b. [v1.3] Evaluasi per Kondisi dengan Pencocokan IoU |
| 39 | code | `v13-038` | from ultralytics import YOLO |
| 40 | markdown | `b680899a` | --- |
| 41 | code | `5c8abf9c` | from ultralytics import YOLO |
| 42 | code | `459bb1c2` | # --- Galeri Visual Error --- |
| 43 | markdown | `0f4e0d64` | --- |
| 44 | code | `fc3b8b6e` | from ultralytics import YOLO |
| 45 | markdown | `v13-044` | --- |
| 46 | code | `v13-045` | from ultralytics import YOLO |
| 47 | markdown | `v14-cn0` | ## 14b. [v1.4] Tabel Nama Kelas (nama latin + nama umum) |
| 48 | code | `v14-cn1` | df_class_names = pd.DataFrame([{ |

### Sel 1

<!-- CELL type=markdown id=85aca41b -->
````markdown
# Deteksi dan Klasifikasi Jenis Tanaman Bromelia — YOLOv8 From Scratch

Pipeline lengkap: pembersihan data → preprocessing → anotasi → training → evaluasi → inferensi.

**Peneliti:** Muhammad Rizal Nurfirdaus (NIM 20230810088)  
**Program Studi:** Teknik Informatika, Fakultas Ilmu Komputer, Universitas Kuningan  
**Studi Kasus:** Rumah Bunga Adenium Landscape

---

## 1. Setup

Import library, konfigurasi path, dan parameter global.
````

### Sel 2

<!-- CELL type=markdown id=v13-001 -->
````markdown
---
## Catatan Revisi v1.3 (saran tambahan, sel lama tidak dihapus)
Semua perubahan bertanda **`[v1.3]`** di komentar kode. Struktur, urutan bagian, nama variabel, **from scratch**, 5 kelas (`nc=5`), augmentasi offline setelah pembagian, dan alur Roboflow (`prepared_640` → `annotated_export`) **tidak diubah**.

| Sel | Perubahan | Cara menonaktifkan |
|---|---|---|
| 1.3 | `CLASS_ALIASES` + peringatan folder yang tidak terpetakan. **[v1.4] D4 selesai:** nama kelas = nama latin; `Neoregelia johannis` (Hijau) menggantikan Fireball pada ID 1; Polkadot = *N. punctatissima*; `COMMON_NAMES` menyimpan nama umum | biarkan `{}` |
| **1.3b (baru)** | Parameter tambahan, fungsi pemetaan nama berkas, skala tumpang tindih | n/a |
| 3 (sel 3.3) | `BLUR_NORMALIZE_SIDE` (opsional) | default `None` = perilaku lama |
| **3.5 (baru)** | Filter kecerahan/ukuran dan fungsi `select_subset` (maks 500 per kelas, beragam lintas sesi; KTA 1 dan 2) | `RUN_EXTRA_FILTERS=False`, `RUN_SELECTION=False` |
| 4 | Jendela sesi `SESSION_WINDOW_MINUTES` (dulu 1 menit); satu video = satu kelompok (dulu batch 15 frame, bisa memecah satu video ke beberapa subset); pemilihan subset sebelum pembagian | `SESSION_WINDOW_MINUTES=1`, `VIDEO_FRAMES_PER_GROUP=15` |
| **4.1 (baru)** | Verifikasi anti-leakage (sesi dan video), kecukupan data per kelas, sebaran pagi/siang | n/a |
| 5 | Kolom metadata tambahan: `overlap_pct`, `background`, `source`, `validated` | n/a |
| **7.1 / 7.3 / 7.4 (baru)** | Pemetaan ulang class ID Roboflow, pra-pemeriksaan data.yaml, validasi label, `overlap_pct` otomatis | n/a |
| 8 | Kelas minoritas augmentasi otomatis | `MINORITY_CLASS_ID_OVERRIDE=1` |
| **9.3 (baru)** | Seed/model dipilih dari **validation**, bukan test (sel 10, 11, 12, 13 ikut memakai `BEST_SEED_BY_VAL`) | n/a |
| 11 | Perbaikan pencocokan nama berkas; **11b (baru)** evaluasi per kondisi dengan IoU | n/a |
| **14 (baru)** | Ekspor TFLite untuk Android **[D3]** | `RUN_EXPORT_TFLITE=False` |
| **14b (baru)** | `reports/class_names.csv` (nama latin + nama umum) | n/a |

**Penting bila anotasi sudah berjalan** pada `prepared_640` lama: jangan jalankan ulang bagian 3-5 dengan data atau parameter berbeda karena himpunan citra dan pembagian akan berubah dan label lama tidak cocok. Untuk membekukan, set `RUN_SELECTION=False`, `SESSION_WINDOW_MINUTES=1`, `VIDEO_FRAMES_PER_GROUP=15`.
````

### Sel 3

<!-- CELL type=code id=9259d1e1 -->
````python
# === 1.1 Dependensi & Pengecekan GPU ===
import sys

IN_COLAB = 'google.colab' in sys.modules

if IN_COLAB:
    print('Menjalankan di Google Colab. Memasang dependensi...')
    !pip install -q ultralytics opencv-python-headless imagehash tqdm pyyaml albumentations seaborn gdown

# Pengecekan akselerasi GPU
import torch
print('=' * 60)
if torch.cuda.is_available():
    print(f'✓ GPU Aktif: {torch.cuda.get_device_name(0)}')
    !nvidia-smi
else:
    print('ℹ GPU tidak terdeteksi (menggunakan CPU).')
    if IN_COLAB:
        print('⚠ Saran di Colab: Pilih menu Runtime -> Change runtime type -> T4 GPU')
print('=' * 60)
````

### Sel 4

<!-- CELL type=code id=42f74ac0 -->
````python
# === 1.2 Salin & Ekstrak raw_dataset.zip dari Google Drive ke Colab ===
import os
import sys
import shutil
from pathlib import Path

IN_COLAB = 'google.colab' in sys.modules

if IN_COLAB:
    # 1. Mount Google Drive
    from google.colab import drive
    drive.mount('/content/drive')
    
    # 2. Path zip di Google Drive & lokal Colab
    drive_zip = Path('/content/drive/MyDrive/raw_dataset.zip')
    local_zip = Path('/content/raw_dataset.zip')
    raw_dir = Path('/content/raw_dataset')
    
    # Bersihkan folder raw_dataset yang mungkin corrupt dari ekstraksi sebelumnya
    print('Mempersiapkan ekstraksi bersih...')
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(exist_ok=True)
    
    # 3. Salin zip ke SSD lokal Colab terlebih dahulu (menghindari timeout Google Drive FUSE)
    if drive_zip.exists():
        print(f'1/3 Menyalin {drive_zip} ke SSD lokal Colab ({local_zip})...')
        !cp -f /content/drive/MyDrive/raw_dataset.zip /content/raw_dataset.zip
    else:
        print('Zip di MyDrive tidak ditemukan, mencoba unduh via gdown...')
        !gdown --id 1_siEscyiFpgoaG_Oz0R04UXV73glyWK5 -O /content/raw_dataset.zip
    
    # 4. Ekstrak langsung di SSD lokal Colab
    print('2/3 Mengekstrak raw_dataset.zip di SSD lokal Colab...')
    !unzip -q -o /content/raw_dataset.zip -d /content/raw_dataset/
    
    # 5. Hapus file zip lokal untuk menghemat kapasitas disk
    if local_zip.exists():
        local_zip.unlink()
    
    # 6. Tangani struktur nesting jika zip berisi folder raw_dataset di dalamnya
    nested_dir = raw_dir / 'raw_dataset'
    if nested_dir.exists() and nested_dir.is_dir():
        for sub in list(nested_dir.iterdir()):
            target = raw_dir / sub.name
            if target.exists():
                shutil.rmtree(target)
            shutil.move(str(sub), str(target))
        nested_dir.rmdir()
    
    # Tangani jika ada folder yang terekstrak di /content (di luar raw_dataset)
    for item in Path('/content').iterdir():
        if item.is_dir() and item != raw_dir and (item.name.startswith('Bromelia') or 'Terdefinisi' in item.name):
            target = raw_dir / item.name.strip()
            if not target.exists():
                shutil.move(str(item), str(target))
            else:
                for f in item.iterdir():
                    tf = target / f.name
                    if not tf.exists():
                        shutil.move(str(f), str(tf))
                if not list(item.iterdir()):
                    item.rmdir()
    
    print('3/3 ✓ Ekstraksi dan konsolidasi dataset selesai!')
else:
    print('Menjalankan di lingkungan lokal.')
````

### Sel 5

<!-- CELL type=code id=5c50e216 -->
````python
# === 1.3 Import Library, Konfigurasi Path & Parameter Global ===
import os
import sys
import re
import hashlib
import shutil
import random
import warnings
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
from PIL import Image, ExifTags
import imagehash
from tqdm.auto import tqdm
from sklearn.model_selection import GroupShuffleSplit

warnings.filterwarnings('ignore')

# === Paths ===
ROOT = Path('.').resolve()
RAW_DIR = ROOT / 'raw_dataset'
PREPARED_DIR = ROOT / 'prepared_640'
ANNOTATED_DIR = ROOT / 'annotated_export'
DATASET_DIR = ROOT / 'dataset'
REPORTS_DIR = ROOT / 'reports'
RUNS_DIR = ROOT / 'runs'

for d in [REPORTS_DIR, RUNS_DIR]:
    d.mkdir(exist_ok=True)

# === Definisi Kelas Target ===
CLASS_DEFINITIONS = [
    # [v1.4] Nama kelas = NAMA LATIN. Keyword folder mencakup nama latin dan nama pedagang/botani Indonesia.
    (0, 'Neoregelia punctatissima', ['punctatissima', 'polkadot', 'tokek']),
    (1, 'Neoregelia johannis',       ['johannis', 'hijau']),          # [v1.4] menggantikan Fireball (nama pedagang: Hijau)
    (2, 'Vriesea carinata',          ['carinata', 'ekor_naga', 'ekor naga']),
    (3, 'Neoregelia carolinae',      ['carolinae', 'tricolor']),
    (4, 'Tidak Terdefinisi',          ['tidak terdefinisi', 'undefined']),
]

# [v1.4] Keterangan nama umum (pedagang Indonesia / botani Indonesia). Model dilatih dengan nama latin;
# nama umum dipakai untuk tampilan (inferensi, labels_display, aplikasi Android).
COMMON_NAMES = {
    0: ['Polkadot', 'Tokek'],   # Polkadot = nama pedagang Indonesia; 'Tokek' dipakai pada proposal awal
    1: ['Hijau'],               # nama pedagang Indonesia
    2: ['Ekor Naga'],           # nama botani Indonesia
    3: ['Tricolor'],            # nama botani Indonesia
    4: [],
}
SHOW_COMMON_NAME = True         # tampilkan nama umum di samping nama latin pada hasil inferensi
DISPLAY_NAMES = {cid: (f"{cname} ({' / '.join(COMMON_NAMES[cid])})" if COMMON_NAMES.get(cid) else cname)
                 for cid, cname, _ in CLASS_DEFINITIONS}

# Normalisasi folder: hilangkan spasi di akhir/awal nama folder jika ada
if RAW_DIR.exists():
    for d in list(RAW_DIR.iterdir()):
        if d.is_dir() and d.name != d.name.strip():
            clean_name = d.name.strip()
            target_path = d.parent / clean_name
            if not target_path.exists():
                d.rename(target_path)

# Pemetaan otomatis folder aktual di raw_dataset/ ke kelas target (kebal variasi spasi/kapitalisasi)
CLASS_MAP = {}
if RAW_DIR.exists():
    for d in sorted(RAW_DIR.iterdir()):
        if not d.is_dir():
            continue
        d_clean = d.name.strip().lower()
        for cid, cname, keywords in CLASS_DEFINITIONS:
            if any(k in d_clean for k in keywords):
                CLASS_MAP[d.name] = (cid, cname)
                break

# [v1.3] Alias manual (opsional) untuk folder yang namanya tidak cocok dengan keyword di atas.
# [v1.4] D4 selesai: Polkadot = N. punctatissima, Hijau = N. johannis sudah ada di keyword CLASS_DEFINITIONS.
# Contoh bila perlu: CLASS_ALIASES = {'Nama Folder Lain': 0}   (angka = class ID pada CLASS_DEFINITIONS)
CLASS_ALIASES = {}
if RAW_DIR.exists():
    _id2name = {c: n for c, n, _ in CLASS_DEFINITIONS}
    for _fname, _cid in CLASS_ALIASES.items():
        if (RAW_DIR / _fname).exists():
            CLASS_MAP[_fname] = (_cid, _id2name[_cid])
    _unmapped = [d.name for d in sorted(RAW_DIR.iterdir()) if d.is_dir() and d.name not in CLASS_MAP]
    if _unmapped:
        print('⚠ [v1.3] Folder di raw_dataset/ yang TIDAK terpetakan ke kelas mana pun (akan diabaikan):', _unmapped)
        print('   Tambahkan keyword ke CLASS_DEFINITIONS atau isi CLASS_ALIASES bila folder ini memang kelas target.')

# Fallback jika raw_dataset belum diekstrak
if not CLASS_MAP:
    CLASS_MAP = {
        'Bromelia Polkadot':                 (0, 'Neoregelia punctatissima'),   # [v1.4]
        'Bromelia Hijau':                    (1, 'Neoregelia johannis'),        # [v1.4]
        'Bromelia Vriesea carinata':         (2, 'Vriesea carinata'),
        'Bromelia Neoregelia carolinae':     (3, 'Neoregelia carolinae'),
        'Tidak Terdefinisi':                 (4, 'Tidak Terdefinisi'),
    }

# Standard lookup dictionaries
ID_TO_NAME = {cid: cname for cid, cname, _ in CLASS_DEFINITIONS}
NAME_TO_ID = {cname: cid for cid, cname, _ in CLASS_DEFINITIONS}

# ============================================================
# PARAMETER GLOBAL (PRD Bagian 8.2 & 10.1)
# ============================================================
UNDEFINED_AS_CLASS = True       # True = kelas ke-5 (nc:5); False = background (nc:4)
BLUR_THRESHOLD = 100            # Varians Laplacian minimum citra tajam
DHASH_THRESHOLD = 5             # Hamming distance threshold near-duplicate
SPLIT_RATIO = [0.7, 0.2, 0.1]  # train (70%) / val (20%) / test (10%)
SEEDS = [42, 123, 2024]         # Multi-seed untuk evaluasi mean ± std (FR-14)
MODEL_YAML = 'yolov8n.yaml'     # Arsitektur acak tanpa pretrained weights (from scratch)
IMG_SIZE = 640
EPOCHS = 300
PATIENCE = 50
BATCH = 16
RUN_TUNING = False              # True untuk hyperparameter tuning opsional

# Ekstensi citra yang didukung
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

# === Verifikasi dan Ringkasan Setup ===
print('=' * 60)
print('RINGKASAN KONFIGURASI PROYEK')
print('=' * 60)
print(f'Working ROOT Directory : {ROOT}')
print(f'Jumlah Kelas Aktif     : {len(ID_TO_NAME) if UNDEFINED_AS_CLASS else len(ID_TO_NAME) - 1}')
print(f'Model Architecture     : {MODEL_YAML} (Pretrained=False / From Scratch)')
print(f'Image Size             : {IMG_SIZE} x {IMG_SIZE}')
print(f'Epochs & Patience      : {EPOCHS} epochs (Early stopping patience={PATIENCE})')
print(f'Batch Size             : {BATCH}')
print(f'Random Seeds           : {SEEDS}')
print(f'Split Ratio            : Train {SPLIT_RATIO[0]*100:.0f}% / Val {SPLIT_RATIO[1]*100:.0f}% / Test {SPLIT_RATIO[2]*100:.0f}%')
print(f'Blur & dHash Threshold : Blur<{BLUR_THRESHOLD}, dHash<={DHASH_THRESHOLD}')
print()

# Tampilkan status SEMUA 5 kelas target
print('Status Folder Kelas (raw_dataset/):')
total_found = 0
for cid, cname, _ in CLASS_DEFINITIONS:
    matching_folders = [fname for fname, (fcid, _) in CLASS_MAP.items() if fcid == cid]
    if matching_folders:
        fname = matching_folders[0]
        p = RAW_DIR / fname
        cnt = len([f for f in p.glob('*') if f.suffix.lower() in IMG_EXTS]) if p.exists() else 0
        total_found += cnt
        status = '✓ Ditemukan' if cnt > 0 else '✗ Folder Kosong'
        print(f'  [{cid}] {cname:<30} : {cnt:>5} citra ({status}) [folder: {fname}]')
    else:
        print(f'  [{cid}] {cname:<30} :     0 citra (✗ Tidak Ada di raw_dataset/)')

print(f'Total citra mentah terdeteksi: {total_found}')
````

### Sel 6

<!-- CELL type=code id=v13-005 -->
````python
# === 1.3b [v1.3] Parameter tambahan & fungsi bantu ===
# Parameter pada sel 1.3 TIDAK diubah. Yang di bawah hanya tambahan.
MIN_PER_CLASS = 300             # batas bawah citra asli bersih per kelas (KTA)
MAX_PER_CLASS = 500             # batas atas (KTA); kelebihan tidak dipakai
MIN_GROUPS_PER_CLASS = 8        # minimal sesi/tanaman berbeda per kelas (peringatan)
RUN_SELECTION = True            # False = pakai semua citra bersih (perilaku lama)
RUN_EXTRA_FILTERS = True        # filter kecerahan dan ukuran minimal
BRIGHTNESS_MIN, BRIGHTNESS_MAX, MIN_SIDE = 40, 220, 320
BLUR_NORMALIZE_SIDE = None      # None = skor blur pada resolusi asli (perilaku lama); 640 = disarankan agar adil antar resolusi
SESSION_WINDOW_MINUTES = 10     # jendela waktu satu sesi (lama: 1)
VIDEO_FRAMES_PER_GROUP = None   # None = satu video satu kelompok (lama: 15)
OVERLAP_BINS = [20, 50]         # rendah < 20 | sedang 20-50 | tinggi > 50 (persen)
MINORITY_CLASS_ID_OVERRIDE = None   # None = otomatis dari jumlah kotak label train
RUN_EXPORT_TFLITE = False       # bagian 14 [D3]

_RF_SUFFIX = re.compile(r'_(jpg|jpeg|png)\.rf\.[0-9a-fA-F]+$', re.I)

def canon_key(name):
    """Kunci kanonik nama berkas: buang sufiks Roboflow (_jpg.rf.<hash>) dan samakan karakter khusus."""
    stem = _RF_SUFFIX.sub('', Path(name).stem)
    return re.sub(r'[^A-Za-z0-9_]+', '-', stem).strip('-').lower()


def read_yolo_boxes(path):
    """Label YOLO -> array (N,5). Poligon dikonversi ke kotak."""
    out = []
    try:
        for line in Path(path).read_text().splitlines():
            v = line.split()
            if len(v) == 5:
                out.append([float(x) for x in v])
            elif len(v) > 5 and (len(v) - 1) % 2 == 0:
                pts = np.array(v[1:], dtype=float).reshape(-1, 2)
                (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
                out.append([float(v[0]), (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])
    except Exception:
        pass
    return np.array(out).reshape(-1, 5)


def overlap_pct_from_boxes(boxes):
    """PRD 7.5: untuk kotak i, o_i = max_j luas(i dan j)/luas(i); nilai citra = max_i o_i (persen)."""
    n = len(boxes)
    if n < 2:
        return 0.0
    xy = np.stack([boxes[:, 1] - boxes[:, 3] / 2, boxes[:, 2] - boxes[:, 4] / 2,
                   boxes[:, 1] + boxes[:, 3] / 2, boxes[:, 2] + boxes[:, 4] / 2], 1)
    area = np.maximum((xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1]), 1e-9)
    best = 0.0
    for i in range(n):
        for j in range(n):
            if i != j:
                iw = max(0.0, min(xy[i, 2], xy[j, 2]) - max(xy[i, 0], xy[j, 0]))
                ih = max(0.0, min(xy[i, 3], xy[j, 3]) - max(xy[i, 1], xy[j, 1]))
                best = max(best, iw * ih / area[i])
    return round(best * 100, 2)


def overlap_category(pct):
    return 'rendah' if pct < OVERLAP_BINS[0] else ('sedang' if pct <= OVERLAP_BINS[1] else 'tinggi')


def build_dataset_index():
    """{kunci kanonik: (split, path citra, path label)} untuk citra asli (bukan _aug_) di dataset/."""
    idx = {}
    for split in ['train', 'val', 'test']:
        d = DATASET_DIR / 'images' / split
        if not d.exists():
            continue
        for img in d.glob('*'):
            if img.suffix.lower() in IMG_EXTS and '_aug_' not in img.stem:
                idx[canon_key(img.name)] = (split, img, DATASET_DIR / 'labels' / split / (img.stem + '.txt'))
    return idx

print('Parameter dan fungsi bantu v1.3 siap.')
````

### Sel 7

<!-- CELL type=code id=58c7ff4e -->
````python
# === 1.4 Ekstraksi Video di raw_dataset ke Gambar ===
def extract_videos_in_raw_dataset(raw_dir=RAW_DIR, interval_sec=0.5, skip_existing=True):
    """
    Pindai setiap folder kelas di raw_dataset/.
    Jika ada file video (.mp4, .mov), ekstrak 1 gambar setiap `interval_sec` detik (default 0.5s)
    langsung ke dalam folder kelas masing-masing dengan format [nama_video]_[nomor_urut].jpg.
    """
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        print(f"Folder raw_dataset '{raw_dir}' belum terdeteksi. Selesaikan langkah 1.2 terlebih dahulu.")
        return
        
    video_exts = {'.mp4', '.mov', '.avi', '.mkv', '.MP4', '.MOV'}
    class_dirs = sorted([d for d in raw_path.iterdir() if d.is_dir()])
    
    if not class_dirs:
        print(f"Tidak ada subfolder kelas di '{raw_dir}'.")
        return
        
    print(f"Memeriksa file video di setiap kelas '{raw_dir}' (interval = {interval_sec} detik)...\n")
    total_videos_all = 0
    total_frames_all = 0
    
    for class_folder in class_dirs:
        video_files = sorted([f for f in class_folder.iterdir() if f.is_file() and f.suffix in video_exts])
        
        if not video_files:
            print(f"[-] {class_folder.name:<35} : Tidak ada file video.")
            continue
            
        print(f"[+] {class_folder.name:<35} : Ditemukan {len(video_files)} video. Mengekstrak...")
        total_videos_all += len(video_files)
        class_frames_count = 0
        
        for video_file in video_files:
            video_stem = video_file.stem
            
            # Cek jika sudah pernah diekstrak sebelumnya agar tidak duplikasi
            first_frame_check = class_folder / f"{video_stem}_0001.jpg"
            if skip_existing and first_frame_check.exists():
                existing_count = len(list(class_folder.glob(f"{video_stem}_*.jpg")))
                print(f"    ℹ {video_file.name}: Sudah diekstrak sebelumnya ({existing_count} gambar). Dilewati.")
                class_frames_count += existing_count
                continue
                
            cap = cv2.VideoCapture(str(video_file))
            if not cap.isOpened():
                print(f"    ⚠ Gagal membuka video: {video_file.name}")
                continue
                
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0:
                fps = 30.0  # fallback jika metadata FPS tidak terbaca
                
            frame_interval = max(1, int(round(fps * interval_sec)))
            frame_idx = 0
            saved_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                if frame_idx % frame_interval == 0:
                    saved_count += 1
                    out_filename = f"{video_stem}_{saved_count:04d}.jpg"
                    out_filepath = class_folder / out_filename
                    cv2.imwrite(str(out_filepath), frame)
                    
                frame_idx += 1
                
            cap.release()
            class_frames_count += saved_count
            print(f"    ✓ {video_file.name}: Berhasil diekstrak {saved_count} gambar.")
            
        total_frames_all += class_frames_count
        print(f"    -> Total gambar dari video kelas ini: {class_frames_count}\n")
        
    print('=' * 60)
    print(f"RINGKASAN: Total {total_videos_all} video diproses, {total_frames_all} gambar siap digunakan di raw_dataset/!")
    print('=' * 60)

# Jalankan ekstraksi video di raw_dataset
extract_videos_in_raw_dataset(raw_dir=RAW_DIR, interval_sec=0.5, skip_existing=True)
````

### Sel 8

<!-- CELL type=markdown id=cabd5a5c -->
````markdown
---
## 2. Pemindaian Data Mentah

Scan `raw_dataset/`, hitung jumlah per kelas, ekstrak EXIF datetime, filter file non-image (video `.mp4`, dll).
````

### Sel 9

<!-- CELL type=code id=778e16ed -->
````python
def get_exif_datetime(img_path):
    """Extract EXIF DateTimeOriginal dari citra. Returns datetime atau None."""
    try:
        img = Image.open(img_path)
        exif = img._getexif()
        if exif:
            for tag_id, value in exif.items():
                tag = ExifTags.TAGS.get(tag_id, tag_id)
                if tag == 'DateTimeOriginal':
                    return datetime.strptime(value, '%Y:%m:%d %H:%M:%S')
    except Exception:
        pass
    return None


def parse_datetime_from_filename(filename):
    """Parse datetime dari nama file seperti IMG_20261109_134223_847.jpg"""
    m = re.search(r'(\d{8})_(\d{6})', filename)
    if m:
        try:
            return datetime.strptime(m.group(1) + m.group(2), '%Y%m%d%H%M%S')
        except ValueError:
            pass
    return None


# Scan semua folder
records = []
skipped_files = []

for folder_name, (class_id, class_name) in CLASS_MAP.items():
    folder_path = RAW_DIR / folder_name
    if not folder_path.exists():
        print(f'WARNING: folder tidak ditemukan: {folder_path}')
        continue
    
    # Skip kelas "Tidak Terdefinisi" jika tidak dijadikan kelas
    if not UNDEFINED_AS_CLASS and class_name == 'Tidak Terdefinisi':
        print(f'SKIP: {folder_name} (UNDEFINED_AS_CLASS=False)')
        continue
    
    for f in sorted(folder_path.iterdir()):
        if f.suffix.lower() not in IMG_EXTS:
            skipped_files.append({'file': str(f.relative_to(ROOT)), 'reason': f'non-image ({f.suffix})'})
            continue
        
        exif_dt = get_exif_datetime(f)
        fname_dt = parse_datetime_from_filename(f.name)
        dt = exif_dt or fname_dt
        
        records.append({
            'filename': f.name,
            'filepath': str(f),
            'rel_path': str(f.relative_to(ROOT)),
            'folder': folder_name,
            'class_id': class_id,
            'class': class_name,
            'datetime': dt,
            'hour': dt.hour if dt else None,
        })

df_raw = pd.DataFrame(records)

print(f'Total citra ditemukan: {len(df_raw)}')
print(f'File non-image dilewati: {len(skipped_files)}')
print()
print('Jumlah per kelas:')
print(df_raw['class'].value_counts().to_string())
print()

# Inferensi pencahayaan dari jam EXIF (pagi: <10, siang: >=10)
def infer_lighting(hour):
    if hour is None or pd.isna(hour):
        return 'unknown'
    return 'pagi' if hour < 10 else 'siang'

df_raw['lighting'] = df_raw['hour'].apply(infer_lighting)
print('Distribusi pencahayaan (dari EXIF/filename):')
print(df_raw['lighting'].value_counts().to_string())

if skipped_files:
    print(f'\nFile yang dilewati (contoh):')
    for s in skipped_files[:5]:
        print(f'  {s["file"]} — {s["reason"]}')
````

### Sel 10

<!-- CELL type=markdown id=7fc5bfce -->
````markdown
---
## 3. Pembersihan Data

Tahapan:
1. Deteksi citra corrupt (PIL + cv2)
2. Duplikat byte-identik (MD5)
3. Citra blur (varians Laplacian < threshold)
4. Near-duplicate (dHash, hamming distance)

Hasil dicatat di `reports/cleaning_log.csv`.
````

### Sel 11

<!-- CELL type=code id=7e0f029c -->
````python
cleaning_log = []

# --- 3.1 Deteksi citra corrupt ---
print('=== 3.1 Deteksi citra corrupt ===')
corrupt_indices = []
for idx, row in tqdm(df_raw.iterrows(), total=len(df_raw), desc='Checking corrupt'):
    fp = row['filepath']
    is_corrupt = False
    reason = ''
    
    # PIL check
    try:
        img = Image.open(fp)
        img.verify()
    except Exception as e:
        is_corrupt = True
        reason = f'PIL verify failed: {e}'
    
    # cv2 check
    if not is_corrupt:
        img_cv = cv2.imread(fp)
        if img_cv is None:
            is_corrupt = True
            reason = 'cv2.imread returned None'
    
    if is_corrupt:
        corrupt_indices.append(idx)
        cleaning_log.append({
            'filename': row['filename'], 'class': row['class'],
            'stage': 'corrupt', 'reason': reason
        })

print(f'Citra corrupt: {len(corrupt_indices)}')
df_clean = df_raw.drop(corrupt_indices).reset_index(drop=True)

# --- 3.2 Deteksi duplikat MD5 ---
print('\n=== 3.2 Deteksi duplikat MD5 ===')
md5_map = defaultdict(list)
for idx, row in tqdm(df_clean.iterrows(), total=len(df_clean), desc='Computing MD5'):
    with open(row['filepath'], 'rb') as fh:
        h = hashlib.md5(fh.read()).hexdigest()
    md5_map[h].append(idx)

dup_indices = []
for h, indices in md5_map.items():
    if len(indices) > 1:
        for i in indices[1:]:
            dup_indices.append(i)
            cleaning_log.append({
                'filename': df_clean.loc[i, 'filename'],
                'class': df_clean.loc[i, 'class'],
                'stage': 'md5_duplicate',
                'reason': f'duplicate of {df_clean.loc[indices[0], "filename"]}'
            })

print(f'Duplikat MD5: {len(dup_indices)}')
df_clean = df_clean.drop(dup_indices).reset_index(drop=True)

# --- 3.3 Deteksi blur (varians Laplacian) ---
print(f'\n=== 3.3 Deteksi blur (threshold={BLUR_THRESHOLD}) ===')
blur_indices = []
blur_scores = []
for idx, row in tqdm(df_clean.iterrows(), total=len(df_clean), desc='Checking blur'):
    img = cv2.imread(row['filepath'], cv2.IMREAD_GRAYSCALE)
    if img is None:
        continue
    if BLUR_NORMALIZE_SIDE:   # [v1.3] normalisasi resolusi agar skor blur adil antar foto/video (None = perilaku lama)
        _s = BLUR_NORMALIZE_SIDE / max(img.shape[:2])
        if _s < 1:
            img = cv2.resize(img, (int(img.shape[1] * _s), int(img.shape[0] * _s)), interpolation=cv2.INTER_AREA)
    lap_var = cv2.Laplacian(img, cv2.CV_64F).var()
    blur_scores.append({'idx': idx, 'score': lap_var})
    if lap_var < BLUR_THRESHOLD:
        blur_indices.append(idx)
        cleaning_log.append({
            'filename': row['filename'], 'class': row['class'],
            'stage': 'blur', 'reason': f'laplacian_var={lap_var:.1f}'
        })

print(f'Citra blur: {len(blur_indices)}')
df_clean = df_clean.drop(blur_indices).reset_index(drop=True)

# --- 3.4 Deteksi near-duplicate (dHash) ---
print(f'\n=== 3.4 Deteksi near-duplicate (dHash, threshold={DHASH_THRESHOLD}) ===')
hashes = {}  # {class_name: [(idx, hash), ...]}
near_dup_indices = []

for idx, row in tqdm(df_clean.iterrows(), total=len(df_clean), desc='Computing dHash'):
    try:
        img = Image.open(row['filepath'])
        h = imagehash.dhash(img)
    except Exception:
        continue
    
    cls = row['class']
    is_near_dup = False
    for existing_idx, existing_h in hashes.get(cls, []):
        if h - existing_h <= DHASH_THRESHOLD:
            near_dup_indices.append(idx)
            cleaning_log.append({
                'filename': row['filename'], 'class': cls,
                'stage': 'near_duplicate',
                'reason': f'similar to {df_clean.loc[existing_idx, "filename"]} (dist={h - existing_h})'
            })
            is_near_dup = True
            break
    if not is_near_dup:
        hashes.setdefault(cls, []).append((idx, h))

print(f'Near-duplicate: {len(near_dup_indices)}')
df_clean = df_clean.drop(near_dup_indices).reset_index(drop=True)

# --- Ringkasan ---
print(f'\n{"="*50}')
print(f'RINGKASAN PEMBERSIHAN DATA')
print(f'{"="*50}')
print(f'Total awal   : {len(df_raw)}')
print(f'Corrupt      : {len(corrupt_indices)}')
print(f'Duplikat MD5 : {len(dup_indices)}')
print(f'Blur         : {len(blur_indices)}')
print(f'Near-dup     : {len(near_dup_indices)}')
print(f'Total dibuang: {len(df_raw) - len(df_clean)}')
print(f'Sisa bersih  : {len(df_clean)}')
print()
print('Jumlah bersih per kelas:')
print(df_clean['class'].value_counts().to_string())

# Simpan log
df_log = pd.DataFrame(cleaning_log)
df_log.to_csv(REPORTS_DIR / 'cleaning_log.csv', index=False)
print(f'\nLog pembersihan disimpan: {REPORTS_DIR / "cleaning_log.csv"}')

# Visualisasi distribusi skor blur
if blur_scores:
    scores = [b['score'] for b in blur_scores]
    plt.figure(figsize=(10, 4))
    plt.hist(scores, bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(x=BLUR_THRESHOLD, color='red', linestyle='--', label=f'Threshold={BLUR_THRESHOLD}')
    plt.xlabel('Laplacian Variance')
    plt.ylabel('Jumlah Citra')
    plt.title('Distribusi Skor Blur (Laplacian Variance)')
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / 'blur_distribution.png', dpi=150, bbox_inches='tight')
    plt.show()
````

### Sel 12

<!-- CELL type=code id=v13-011 -->
````python
# === 3.5 [v1.3] Filter tambahan & fungsi pemilihan subset (KTA: 300-500 citra asli per kelas) ===
# Filter kecerahan/ukuran: melengkapi sel 3.1-3.4 (tidak menggantikan).
if RUN_EXTRA_FILTERS:
    extra_bad = {}
    for idx, row in tqdm(df_clean.iterrows(), total=len(df_clean), desc='Kecerahan/ukuran'):
        g = cv2.imread(row['filepath'], cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        b, s = float(g.mean()), min(g.shape[:2])
        if s < MIN_SIDE:
            extra_bad[idx] = ('too_small', f'min_side={s}')
        elif b < BRIGHTNESS_MIN:
            extra_bad[idx] = ('too_dark', f'mean_gray={b:.0f}')
        elif b > BRIGHTNESS_MAX:
            extra_bad[idx] = ('too_bright', f'mean_gray={b:.0f}')
    for idx, (stage, reason) in extra_bad.items():
        cleaning_log.append({'filename': df_clean.loc[idx, 'filename'], 'class': df_clean.loc[idx, 'class'],
                             'stage': stage, 'reason': reason})
    df_clean = df_clean.drop(list(extra_bad)).reset_index(drop=True)
    pd.DataFrame(cleaning_log).to_csv(REPORTS_DIR / 'cleaning_log.csv', index=False)
    print('Dibuang oleh filter tambahan:', dict(pd.Series([v[0] for v in extra_bad.values()]).value_counts()) or 0)
    print('Sisa bersih:', len(df_clean))


def select_subset(df, cap=None, seed=None):
    """Pilih maksimal `cap` citra per kelas secara beragam: round-robin antar session_id (bukan acak murni)."""
    cap = cap or MAX_PER_CLASS
    rng = random.Random(SEEDS[0] if seed is None else seed)
    keep = []
    for cls_name, d in df.groupby('class'):
        by = defaultdict(list)
        for idx, sid in d['session_id'].items():
            by[sid].append(idx)
        for sid in by:
            rng.shuffle(by[sid])
        order, chosen = sorted(by), []
        while len(chosen) < min(cap, len(d)) and any(by.values()):
            for sid in order:
                if by[sid] and len(chosen) < cap:
                    chosen.append(by[sid].pop())
        keep += chosen
    return df.loc[sorted(keep)].reset_index(drop=True)
````

### Sel 13

<!-- CELL type=markdown id=f31a2ff2 -->
````markdown
---
## 4. Pengelompokan Sesi dan Pembagian Dataset

- Kelompokkan citra berdasarkan sesi pemotretan (EXIF datetime atau pola filename).
- Bagi 70/20/10 per kelas menggunakan `GroupShuffleSplit` agar foto dari sesi yang sama tidak tersebar ke subset berbeda (**anti data leakage**).
- Pembagian dilakukan **sebelum** augmentasi.
````

### Sel 14

<!-- CELL type=code id=ac169559 -->
````python
def assign_session_id(row):
    """
    Tentukan session_id / burst_id per tanaman:
    - Foto burst HP: dikelompokkan per prefix timestamp burst (misal IMG_20261109_141348833).
    - Foto dengan timestamp detik: dikelompokkan per jendela 1-menit.
    - Foto bernomor / frame video: dikelompokkan per batch 15 foto.
    """
    fname = row['filename']
    cls = row['class']
    dt = row['datetime']
    
    # 1. Burst timestamp dengan milidetik (misal IMG_20261109_141348833_BURST0001)
    m_burst = re.search(r'(IMG_\d{8}_\d{9})', fname)
    if m_burst:
        return f"{cls}_{m_burst.group(1)}"
        
    # 2. Timestamp standar (dikelompokkan per jendela SESSION_WINDOW_MINUTES menit)
    #    [v1.3] dulu jendela 1 menit; SESSION_WINDOW_MINUTES = 1 mengembalikan perilaku lama
    if pd.notna(dt):
        _w = max(1, int(SESSION_WINDOW_MINUTES))
        _m = (dt.minute // _w) * _w if _w < 60 else 0
        return f"{cls}_{dt.strftime('%Y%m%d_%H')}{_m:02d}"
    m_ts = re.search(r'IMG_(\d{8}_\d{4})', fname)
    if m_ts:
        return f"{cls}_{m_ts.group(1)}"
        
    # 3. Nomor berurutan / frame video (batch 15 frame per pot)
    m_num = re.search(r'\((\d+)\)', fname)
    if m_num:
        batch = int(m_num.group(1)) // 15
        return f"{cls}_batch_{batch}"
        
    m_frame = re.search(r'_(\d{4})\.jpg', fname)
    if m_frame:
        base = re.sub(r'_\d{4}\.jpg', '', fname)
        if VIDEO_FRAMES_PER_GROUP is None:   # [v1.3] satu video = satu kelompok (anti-leakage); set 15 = perilaku lama
            return f"{cls}_{base}_video"
        batch = int(m_frame.group(1)) // int(VIDEO_FRAMES_PER_GROUP)
        return f"{cls}_{base}_batch_{batch}"
        
    return f"{cls}_unknown"


df_clean['session_id'] = df_clean.apply(assign_session_id, axis=1)
print(f'Jumlah sesi/burst unik: {df_clean["session_id"].nunique()}')
print()

# [v1.3] Pemilihan subset maksimal MAX_PER_CLASS per kelas (catatan KTA 1 dan 2), beragam lintas sesi.
# Pembagian train/val/test di bawah tetap dilakukan SEBELUM augmentasi.
if RUN_SELECTION:
    _before = df_clean['class'].value_counts()
    df_clean = select_subset(df_clean)
    print(f'Pemilihan subset (maksimal {MAX_PER_CLASS} per kelas):')
    print(pd.DataFrame({'sebelum': _before, 'sesudah': df_clean['class'].value_counts()}).to_string())
    print()

# --- Pembagian Grup Berimbang (Balanced Group Partitioning) per Kelas ---
# Memastikan rasio 70% Train / 20% Val / 10% Test tercapai presisi untuk setiap kelas
# sekaligus menjamin ZERO data leakage (1 sesi/burst utuh masuk ke 1 split saja).

def split_groups_balanced(group_sizes, target_ratios=(0.7, 0.2, 0.1), seed=42):
    random.seed(seed)
    items = list(group_sizes.items())
    random.shuffle(items)
    # Urutkan dari sesi terbesar untuk alokasi greedy optimal
    items.sort(key=lambda x: x[1], reverse=True)
    
    total = sum(c for _, c in items)
    targets = [r * total for r in target_ratios]
    
    bins = [[], [], []]
    bin_counts = [0, 0, 0]
    
    for gid, count in items:
        # Masukkan ke split yang paling defisit terhadap target
        deficits = [targets[i] - bin_counts[i] for i in range(3)]
        best_bin = deficits.index(max(deficits))
        bins[best_bin].append(gid)
        bin_counts[best_bin] += count
        
    return set(bins[0]), set(bins[1]), set(bins[2])


df_clean['split'] = ''

for cls_name in df_clean['class'].unique():
    mask = df_clean['class'] == cls_name
    cls_df = df_clean[mask]
    
    # Hitung ukuran masing-masing grup sesi pada kelas ini
    group_sizes = cls_df['session_id'].value_counts().to_dict()
    
    train_groups, val_groups, test_groups = split_groups_balanced(
        group_sizes,
        target_ratios=SPLIT_RATIO,
        seed=SEEDS[0]
    )
    
    # Berikan label split berdasarkan grup
    df_clean.loc[mask & df_clean['session_id'].isin(train_groups), 'split'] = 'train'
    df_clean.loc[mask & df_clean['session_id'].isin(val_groups), 'split'] = 'val'
    df_clean.loc[mask & df_clean['session_id'].isin(test_groups), 'split'] = 'test'

print('Distribusi split:')
print(df_clean['split'].value_counts().to_string())
print()
print('Distribusi split per kelas:')
print(pd.crosstab(df_clean['class'], df_clean['split']).to_string())

# Verifikasi tidak ada session leakage
print()
has_leakage = False
for cls_name in df_clean['class'].unique():
    cls_df = df_clean[df_clean['class'] == cls_name]
    for s1, s2 in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        sessions_1 = set(cls_df[cls_df['split'] == s1]['session_id'])
        sessions_2 = set(cls_df[cls_df['split'] == s2]['session_id'])
        overlap = sessions_1 & sessions_2
        if overlap:
            print(f'⚠ WARNING: session leakage [{cls_name}] {s1}/{s2}: {overlap}')
            has_leakage = True

if not has_leakage:
    print('✓ Tidak ada session leakage terdeteksi (Anti Data Leakage Berhasil)')
````

### Sel 15

<!-- CELL type=code id=v13-014 -->
````python
# === 4.1 [v1.3] Verifikasi anti-leakage & kecukupan data per kelas ===
rep_rows = []
for cls_name, d in df_clean.groupby('class'):
    rep_rows.append({'class': cls_name, 'citra': len(d), 'sesi': d['session_id'].nunique(),
                     'train': (d['split'] == 'train').sum(), 'val': (d['split'] == 'val').sum(), 'test': (d['split'] == 'test').sum()})
    if len(d) < MIN_PER_CLASS:
        print(f'⚠ {cls_name}: {len(d)} citra < minimal {MIN_PER_CLASS} (KTA). Tambah sesi pemotretan.')
    if d['session_id'].nunique() < MIN_GROUPS_PER_CLASS:
        print(f'⚠ {cls_name}: hanya {d["session_id"].nunique()} sesi (< {MIN_GROUPS_PER_CLASS}). Tulis sebagai keterbatasan atau tambah tanaman/sesi berbeda.')
print(pd.DataFrame(rep_rows).to_string(index=False))

# Leakage tingkat video: frame dari satu video tidak boleh terpisah antar subset
_vid = df_clean['filename'].str.extract(r'^(.*)_\d{4}\.jpg$')[0]
_chk = df_clean.assign(video=_vid).dropna(subset=['video']).groupby(['class', 'video'])['split'].nunique()
if (_chk > 1).any():
    print('⚠ Ada video yang frame-nya tersebar ke >1 subset (leakage):', list(_chk[_chk > 1].index)[:10])
    print('  Pastikan VIDEO_FRAMES_PER_GROUP=None (satu video satu kelompok).')
else:
    print('✓ Tidak ada video yang terpecah antar subset')

# Nama berkas kembar lintas kelas akan saling menimpa di dataset/
_dup = df_clean['filename'].duplicated(keep=False)
if _dup.any():
    print(f'⚠ {int(_dup.sum())} nama berkas kembar lintas kelas (bisa saling menimpa). Contoh:', df_clean.loc[_dup, "filename"].head(5).tolist())

# Sebaran kondisi pada test (untuk rumusan masalah 3)
print('\nSebaran pencahayaan pada TEST:', df_clean[df_clean['split'] == 'test']['lighting'].value_counts().to_dict())
if (df_clean[df_clean['split'] == 'test']['lighting'] == 'pagi').sum() < 20:
    print('⚠ Citra test dengan pencahayaan pagi < 20: analisis pagi vs siang bersifat eksploratori atau tambah sesi pagi untuk test.')
````

### Sel 16

<!-- CELL type=markdown id=d00bdf99 -->
````markdown
---
## 5. Pra-pemrosesan (Resize 640×640 Letterbox)

- Resize semua citra bersih ke 640×640 dengan letterboxing (padding abu-abu 114).
- Simpan ke `prepared_640/{train,val,test}/<class_name>/`.
- Tulis `metadata.csv`.
````

### Sel 17

<!-- CELL type=code id=7dfcb718 -->
````python
def letterbox_resize(img, target_size=640):
    """
    Resize citra dengan letterboxing ke target_size x target_size.
    Mempertahankan aspek rasio, padding dengan abu-abu (114, 114, 114).
    """
    h, w = img.shape[:2]
    scale = min(target_size / h, target_size / w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    top = (target_size - new_h) // 2
    left = (target_size - new_w) // 2
    canvas[top:top+new_h, left:left+new_w] = resized
    return canvas


# Buat direktori output
for split in ['train', 'val', 'test']:
    for cls_name in ID_TO_NAME.values():
        (PREPARED_DIR / split / cls_name).mkdir(parents=True, exist_ok=True)

# Proses dan simpan
metadata_records = []

for idx, row in tqdm(df_clean.iterrows(), total=len(df_clean), desc='Preprocessing 640x640'):
    img = cv2.imread(row['filepath'])
    if img is None:
        continue
    
    resized = letterbox_resize(img, IMG_SIZE)
    
    split = row['split']
    cls_name = row['class']
    out_path = PREPARED_DIR / split / cls_name / row['filename']
    cv2.imwrite(str(out_path), resized)
    
    metadata_records.append({
        'filename': row['filename'],
        'class': cls_name,
        'class_id': row['class_id'],
        'session_id': row['session_id'],
        'plant_id': '',       # Diisi manual nanti
        'lighting': row['lighting'],
        'view': '',           # Diisi manual nanti (top-down / side-view)
        'overlap': '',        # Diisi manual nanti (rendah / sedang / tinggi) [v1.3] otomatis dari label (sel 7.4) bila kosong
        'overlap_pct': '',    # [v1.3] persen tumpang tindih, dihitung otomatis dari label
        'background': '',     # [v1.3] persemaian / sederhana (isi manual)
        'source': 'video' if re.search(r'_\d{4}\.jpg$', row['filename']) else 'foto',   # [v1.3]
        'validated': '',      # [v1.3] validasi jenis oleh pengelola/ahli (ya/tidak, tanggal)
        'split': split,
        'prepared_path': str(out_path.relative_to(ROOT)),
    })

df_meta = pd.DataFrame(metadata_records)
df_meta.to_csv(ROOT / 'metadata.csv', index=False)

print(f'\nMetadata disimpan: {ROOT / "metadata.csv"}')
print(f'Total citra preprocessed: {len(df_meta)}')
print()
print('Distribusi per split:')
print(df_meta['split'].value_counts().to_string())

# Tampilkan sampel per kelas
n_classes = len(ID_TO_NAME)
fig, axes = plt.subplots(1, n_classes, figsize=(4 * n_classes, 4))
if n_classes == 1:
    axes = [axes]
for i, cls_name in enumerate(ID_TO_NAME.values()):
    subset = df_meta[df_meta['class'] == cls_name]
    if len(subset) > 0:
        sample = subset.iloc[0]
        img = cv2.imread(str(ROOT / sample['prepared_path']))
        if img is not None:
            axes[i].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    axes[i].set_title(cls_name, fontsize=8)
    axes[i].axis('off')
plt.suptitle('Sample Preprocessed Images (640×640 Letterbox)')
plt.tight_layout()
plt.savefig(REPORTS_DIR / 'sample_preprocessed.png', dpi=150, bbox_inches='tight')
plt.show()
````

### Sel 18

<!-- CELL type=code id=6d70469f -->
````python
# === Simpan prepared_640.zip ke Google Drive untuk Anotasi Roboflow ===
import shutil, os

SRC = "/content/prepared_640" if os.path.exists("/content/prepared_640") else str(PREPARED_DIR)
DST = "/content/drive/MyDrive/Bromelia" if os.path.exists("/content/drive/MyDrive") else str(ROOT / "drive_export")
os.makedirs(DST, exist_ok=True)

shutil.make_archive(f"{DST}/prepared_640", "zip", SRC)
print("Selesai:", f"{DST}/prepared_640.zip",
      round(os.path.getsize(f"{DST}/prepared_640.zip")/1e6, 1), "MB")
````

### Sel 19

<!-- CELL type=markdown id=ed72a8ff -->
````markdown
---
## 6. Petunjuk Anotasi (Langkah Manual — Roboflow)

Bagian ini **tidak dijalankan sebagai kode**. Ikuti langkah berikut untuk melakukan anotasi bounding box di Roboflow:

### Langkah-langkah:

1. **Buat project di Roboflow**
   - Tipe project: **Object Detection**
   - Nama: `bromelia-classification`

2. **Upload citra dari `prepared_640/`**
   - Upload folder `train/`, `val/`, `test/` secara terpisah.
   - Pastikan setiap citra masuk ke split yang benar.

3. **Definisikan kelas label**
   - `Neoregelia punctatissima` (ID: 0), nama pedagang: Polkadot
   - `Neoregelia johannis` (ID: 1), nama pedagang: Hijau
   - `Vriesea carinata` (ID: 2), nama botani Indonesia: Ekor Naga
   - `Neoregelia carolinae` (ID: 3), nama botani Indonesia: Tricolor
   - `Tidak Terdefinisi` (ID: 4) — hanya jika `UNDEFINED_AS_CLASS=True`

4. **Anotasi bounding box**
   - Satu bounding box per tanaman Bromelia yang terlihat.
   - Kotak harus mencakup seluruh roset tanaman.
   - **Abaikan** objek yang:
     - Terpotong > 50% oleh tepi citra
     - Tertutup berat oleh tanaman lain

5. **Kontrol kualitas**
   - Review acak minimal 10% anotasi.
   - Periksa konsistensi label (terutama antara spesies *Neoregelia* yang mirip).

6. **Ekspor dataset**
   - Format: **YOLOv8**
   - **TANPA** augmentasi dari Roboflow (augmentasi dilakukan di notebook)
   - **TANPA** preprocessing dari Roboflow (sudah 640×640)
   - Simpan hasil ekspor ke folder `annotated_export/`

7. **Struktur hasil ekspor yang diharapkan:**
   ```
   annotated_export/
   ├── train/
   │   ├── images/
   │   └── labels/
   ├── valid/
   │   ├── images/
   │   └── labels/
   ├── test/
   │   ├── images/
   │   └── labels/
   └── data.yaml
   ```

> **Catatan:** Kolom `view` dan `overlap` pada `metadata.csv` harus diisi manual setelah anotasi untuk analisis kondisi lingkungan (Bagian 11).

> **[v1.3]** Setelah ekspor, sel **7.1** memeriksa urutan kelas Roboflow dan memetakan ulang class ID bila berbeda dari `CLASS_DEFINITIONS`, lalu sel **7.4** memvalidasi label dan mengisi `overlap_pct`/`overlap` otomatis. Kolom `view`, `background`, dan `validated` tetap diisi manual.

> **[v1.4]** Gunakan **nama latin** persis seperti di atas sebagai nama kelas di Roboflow. Nama umum hanya keterangan. Sel 7.1 juga mengenali nama umum (Polkadot, Hijau, Ekor Naga, Tricolor) bila terlanjur dipakai. Label lama untuk kelas **Fireball** tidak berlaku lagi untuk ID 1.
````

### Sel 20

<!-- CELL type=markdown id=c69c7553 -->
````markdown
---
## 7. Penyusunan Dataset YOLO

Baca hasil ekspor Roboflow dari `annotated_export/`, susun ke `dataset/images/` dan `dataset/labels/`, serta buat `data.yaml`.
````

### Sel 21

<!-- CELL type=code id=e7da0228 -->
````python
# Mapping split Roboflow -> split dataset
SPLIT_MAP_ROBOFLOW = {'train': 'train', 'valid': 'val', 'test': 'test'}

# Buat direktori dataset
for split in ['train', 'val', 'test']:
    (DATASET_DIR / 'images' / split).mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / 'labels' / split).mkdir(parents=True, exist_ok=True)

total_copied = 0

if ANNOTATED_DIR.exists() and any(ANNOTATED_DIR.iterdir()):
    for rf_split, ds_split in SPLIT_MAP_ROBOFLOW.items():
        # Coba struktur: annotated_export/train/images/
        img_dir = ANNOTATED_DIR / rf_split / 'images'
        lbl_dir = ANNOTATED_DIR / rf_split / 'labels'
        
        if not img_dir.exists():
            # Coba struktur flat: annotated_export/images/train/
            img_dir = ANNOTATED_DIR / 'images' / rf_split
            lbl_dir = ANNOTATED_DIR / 'labels' / rf_split
        
        if not img_dir.exists():
            print(f'WARNING: {rf_split} images not found, skipping')
            continue
        
        for img_file in sorted(img_dir.glob('*')):
            if img_file.suffix.lower() not in IMG_EXTS:
                continue
            
            # Copy image
            dst_img = DATASET_DIR / 'images' / ds_split / img_file.name
            shutil.copy2(str(img_file), str(dst_img))
            
            # Copy label
            lbl_file = lbl_dir / (img_file.stem + '.txt')
            dst_lbl = DATASET_DIR / 'labels' / ds_split / lbl_file.name
            if lbl_file.exists():
                shutil.copy2(str(lbl_file), str(dst_lbl))
            else:
                # Citra background tanpa label
                dst_lbl.touch()
            total_copied += 1
    
    print(f'Total citra disalin ke dataset/: {total_copied}')
else:
    print(f'⚠ annotated_export/ belum ada atau kosong.')
    print('Lakukan anotasi di Roboflow terlebih dahulu (lihat Bagian 6).')
    print('Setelah selesai, ekspor ke annotated_export/ dan jalankan ulang sel ini.')

# Hitung per split
print()
for split in ['train', 'val', 'test']:
    img_path = DATASET_DIR / 'images' / split
    lbl_path = DATASET_DIR / 'labels' / split
    n_img = len([f for f in img_path.glob('*') if f.suffix.lower() in IMG_EXTS]) if img_path.exists() else 0
    n_lbl = len(list(lbl_path.glob('*.txt'))) if lbl_path.exists() else 0
    print(f'{split}: {n_img} images, {n_lbl} labels')
````

### Sel 22

<!-- CELL type=code id=v13-021 -->
````python
# === 7.1 [v1.3] Cek urutan kelas Roboflow & pemetaan ulang class ID ===
# Roboflow menulis class ID mengikuti urutan kelasnya sendiri. Bila berbeda dari CLASS_DEFINITIONS,
# model akan belajar label yang salah TANPA error. Sel ini menulis ulang label dari ekspor dengan ID yang benar
# (aman dijalankan berulang karena sumbernya selalu annotated_export/).
def _norm(s):
    return re.sub(r'[^a-z0-9]+', '_', str(s).lower()).strip('_')

_ydoc = ANNOTATED_DIR / 'data.yaml'
if not _ydoc.exists():
    print('annotated_export/data.yaml tidak ada: pemeriksaan dilewati (pastikan urutan kelas Roboflow = ID pada CLASS_DEFINITIONS).')
else:
    _names = yaml.safe_load(open(_ydoc, encoding='utf-8')).get('names', [])
    if isinstance(_names, dict):
        _names = [_names[k] for k in sorted(_names)]
    def _key(s):
        k = _norm(s)
        return k[len('bromelia_'):] if k.startswith('bromelia_') else k

    _ours = {_key(n): c for c, n, _ in CLASS_DEFINITIONS}
    for _c, _n, _kws in CLASS_DEFINITIONS:            # [v1.4] kenali juga keyword folder dan nama umum
        for _k in list(_kws) + COMMON_NAMES.get(_c, []):
            _ours.setdefault(_key(_k), _c)
    _remap = {}
    for j, n in enumerate(_names):
        if _key(n) not in _ours:
            raise SystemExit(f"Nama kelas Roboflow '{n}' tidak cocok dengan CLASS_DEFINITIONS. Samakan penulisan nama kelas.")
        _remap[j] = _ours[_key(n)]
    print('Pemetaan kelas Roboflow -> notebook:', {_names[j]: i for j, i in _remap.items()})
    if all(j == i for j, i in _remap.items()):
        print('✓ Urutan kelas sama; tidak perlu pemetaan ulang.')
    else:
        _fixed = 0
        for rf_split, ds_split in SPLIT_MAP_ROBOFLOW.items():
            for lab in (ANNOTATED_DIR / rf_split / 'labels').glob('*.txt'):
                lines = []
                for line in lab.read_text().splitlines():
                    v = line.split()
                    if len(v) >= 5:
                        v[0] = str(_remap[int(float(v[0]))])
                        lines.append(' '.join(v))
                (DATASET_DIR / 'labels' / ds_split / lab.name).write_text('\n'.join(lines) + ('\n' if lines else ''))
                _fixed += 1
        print(f'⚠ Urutan kelas berbeda: {_fixed} label ditulis ulang dengan class ID yang benar.')
````

### Sel 23

<!-- CELL type=code id=69721c11 -->
````python
# Generate data.yaml
nc = 5 if UNDEFINED_AS_CLASS else 4
names = {i: ID_TO_NAME[i] for i in range(nc)}

data_yaml = {
    'path': './dataset',   # relative path agar portable antar mesin
    'train': 'images/train',
    'val': 'images/val',
    'test': 'images/test',
    'nc': nc,
    'names': names,
}

yaml_path = ROOT / 'data.yaml'
with open(yaml_path, 'w') as f:
    yaml.dump(data_yaml, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

print(f'data.yaml disimpan: {yaml_path}')
print()
with open(yaml_path) as f:
    print(f.read())
````

### Sel 24

<!-- CELL type=code id=v13-023 -->
````python
# === 7.3 [v1.3] Pra-pemeriksaan dataset untuk Ultralytics ===
# data.yaml memakai path relatif './dataset' (dipertahankan). Ultralytics membaca path relatif terhadap
# datasets_dir miliknya, jadi diarahkan ke ROOT supaya './dataset' ditemukan.
try:
    from ultralytics import settings
    settings.update({'datasets_dir': str(ROOT)})
    from ultralytics.data.utils import check_det_dataset
    _ = check_det_dataset(str(ROOT / 'data.yaml'))
    print('✓ data.yaml terbaca Ultralytics dan dataset ditemukan.')
except Exception as e:
    print('⚠ Pra-pemeriksaan dataset gagal:', e)
````

### Sel 25

<!-- CELL type=code id=v13-024 -->
````python
# === 7.4 [v1.3] Validasi label & skala tumpang tindih otomatis (PRD 7.5, catatan KTA) ===
# Skala: untuk kotak i, o_i = max_j luas(i dan j)/luas(i); overlap_pct = max_i o_i.
# Kategori: rendah < 20%, sedang 20-50%, tinggi > 50%. Satu tanaman = 0%.
DATASET_INDEX = build_dataset_index()
rows, bad = [], []
for key, (split, img, lab) in DATASET_INDEX.items():
    arr = read_yolo_boxes(lab) if lab.exists() else np.zeros((0, 5))
    if len(arr) and ((arr[:, 1:] < 0) | (arr[:, 1:] > 1.0001)).any():
        bad.append(lab.name)
    if len(arr) and ((arr[:, 0] < 0) | (arr[:, 0] >= (5 if UNDEFINED_AS_CLASS else 4))).any():
        bad.append(lab.name)
    rows.append({'key': key, 'split': split, 'n_boxes': len(arr), 'has_label': len(arr) > 0,
                 'overlap_pct': overlap_pct_from_boxes(arr) if len(arr) else None})
df_lab = pd.DataFrame(rows)
if df_lab.empty:
    print('Belum ada citra di dataset/. Selesaikan anotasi dan jalankan sel 7 terlebih dahulu.')
else:
    print(df_lab.groupby('split').agg(citra=('key', 'count'), berlabel=('has_label', 'sum'), kotak=('n_boxes', 'sum')).to_string())
    print('Label bermasalah (koordinat/class ID):', len(set(bad)), sorted(set(bad))[:10])

    meta_path = ROOT / 'metadata.csv'
    if meta_path.exists():
        dm = pd.read_csv(meta_path)
        for c in ['overlap', 'overlap_pct', 'background', 'source', 'validated', 'view']:
            if c not in dm.columns:
                dm[c] = ''
        dm['overlap'] = dm['overlap'].astype('object')
        look = df_lab.set_index('key')
        keys = dm['filename'].map(canon_key)
        pct = keys.map(look['overlap_pct'])
        spl = keys.map(look['split'])
        dm['overlap_pct'] = pct
        fill = dm['overlap'].isna() | (dm['overlap'].astype(str) == '')
        dm.loc[fill & pct.notna(), 'overlap'] = pct[fill & pct.notna()].map(overlap_category)
        dm.to_csv(meta_path, index=False)
        print(f'\nmetadata.csv diperbarui: overlap_pct terisi {int(pct.notna().sum())}/{len(dm)} citra '
              f'(tidak cocok dengan dataset/: {int(pct.isna().sum())}).')
        mis = (spl.notna() & (spl != dm['split'])).sum()
        if mis:
            print(f'⚠ {int(mis)} citra berada di split berbeda antara metadata.csv dan dataset/ (periksa unggahan Roboflow).')
        print(dm[dm['split'] == 'test']['overlap'].value_counts().to_string())
    else:
        print('metadata.csv belum ada (jalankan Bagian 5).')
````

### Sel 26

<!-- CELL type=markdown id=beeda4f8 -->
````markdown
---
## 8. Augmentasi Data Latih

- Augmentasi hanya pada **train set**.
- Teknik: rotasi, horizontal flip, penyesuaian kecerahan.
- Augmentasi tambahan untuk kelas minoritas (dipilih otomatis dari jumlah kotak label) agar lebih seimbang.
- Label bounding box di-update sesuai transformasi.

> **[v1.3]** Kelas minoritas untuk augmentasi tambahan kini dipilih otomatis dari jumlah kotak label pada train (override: `MINORITY_CLASS_ID_OVERRIDE`). Augmentasi tetap hanya pada train dan dilakukan setelah pembagian.
````

### Sel 27

<!-- CELL type=code id=bf7a40a2 -->
````python
def augment_image_and_label(img, labels, aug_type):
    """
    Augmentasi citra dan update label YOLO sesuai transformasi.
    labels: list of [class_id, x_center, y_center, width, height] (normalized)
    Returns: (augmented_img, updated_labels)
    """
    new_labels = []
    
    if aug_type == 'hflip':
        img = cv2.flip(img, 1)
        for lbl in labels:
            new_labels.append([lbl[0], 1.0 - lbl[1], lbl[2], lbl[3], lbl[4]])
    
    elif aug_type == 'rotate90':
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        for lbl in labels:
            new_labels.append([lbl[0], 1.0 - lbl[2], lbl[1], lbl[4], lbl[3]])
    
    elif aug_type == 'rotate180':
        img = cv2.rotate(img, cv2.ROTATE_180)
        for lbl in labels:
            new_labels.append([lbl[0], 1.0 - lbl[1], 1.0 - lbl[2], lbl[3], lbl[4]])
    
    elif aug_type == 'brightness_up':
        factor = random.uniform(1.1, 1.4)
        img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        new_labels = [lbl[:] for lbl in labels]
    
    elif aug_type == 'brightness_down':
        factor = random.uniform(0.6, 0.9)
        img = np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
        new_labels = [lbl[:] for lbl in labels]
    
    else:
        new_labels = [lbl[:] for lbl in labels]
    
    return img, new_labels


def read_yolo_labels(label_path):
    """Baca file label format YOLO."""
    labels = []
    if label_path.exists() and label_path.stat().st_size > 0:
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    labels.append([int(parts[0])] + [float(x) for x in parts[1:5]])
    return labels


def write_yolo_labels(label_path, labels):
    """Tulis file label format YOLO."""
    with open(label_path, 'w') as f:
        for lbl in labels:
            f.write(f"{int(lbl[0])} {lbl[1]:.6f} {lbl[2]:.6f} {lbl[3]:.6f} {lbl[4]:.6f}\n")


# --- Augmentasi ---
train_img_dir = DATASET_DIR / 'images' / 'train'
train_lbl_dir = DATASET_DIR / 'labels' / 'train'

if not train_img_dir.exists() or len(list(train_img_dir.glob('*'))) == 0:
    print('⚠ Train images tidak ditemukan. Selesaikan langkah 6-7 terlebih dahulu.')
else:
    # Augmentasi standar untuk semua kelas
    AUG_TYPES_STANDARD = ['hflip', 'brightness_up', 'brightness_down']
    # Augmentasi tambahan untuk kelas minoritas
    AUG_TYPES_MINORITY = ['hflip', 'rotate90', 'rotate180', 'brightness_up', 'brightness_down']
    
    # [v1.3] Kelas minoritas dipilih otomatis dari jumlah kotak label pada train
    #        (override manual: MINORITY_CLASS_ID_OVERRIDE di sel 1.3b; dulu tetap 1 = Fireball pada data lama)
    if MINORITY_CLASS_ID_OVERRIDE is not None:
        MINORITY_CLASS_ID = MINORITY_CLASS_ID_OVERRIDE
    else:
        _cnt = defaultdict(int)
        for _f in train_lbl_dir.glob('*.txt'):
            if '_aug_' in _f.stem:
                continue
            for _l in read_yolo_labels(_f):
                _cnt[_l[0]] += 1
        MINORITY_CLASS_ID = min(_cnt, key=_cnt.get) if _cnt else 1
        print('Kelas minoritas (otomatis):', ID_TO_NAME.get(MINORITY_CLASS_ID), dict(_cnt))
    
    # Hanya ambil gambar original (bukan yang sudah di-augmentasi)
    train_images = sorted([
        f for f in train_img_dir.iterdir()
        if f.suffix.lower() in IMG_EXTS and '_aug_' not in f.stem
    ])
    
    n_before = len(list(train_img_dir.glob('*')))
    aug_count = 0
    random.seed(SEEDS[0])
    
    for img_file in tqdm(train_images, desc='Augmenting train set'):
        lbl_file = train_lbl_dir / (img_file.stem + '.txt')
        labels = read_yolo_labels(lbl_file)
        img = cv2.imread(str(img_file))
        if img is None:
            continue
        
        has_minority = any(lbl[0] == MINORITY_CLASS_ID for lbl in labels)
        aug_types = AUG_TYPES_MINORITY if has_minority else AUG_TYPES_STANDARD
        
        for aug_type in aug_types:
            aug_img, aug_labels = augment_image_and_label(img.copy(), labels, aug_type)
            
            aug_name = f"{img_file.stem}_aug_{aug_type}{img_file.suffix}"
            aug_img_path = train_img_dir / aug_name
            aug_lbl_path = train_lbl_dir / f"{img_file.stem}_aug_{aug_type}.txt"
            
            cv2.imwrite(str(aug_img_path), aug_img)
            write_yolo_labels(aug_lbl_path, aug_labels)
            aug_count += 1
    
    n_after = len([f for f in train_img_dir.iterdir() if f.suffix.lower() in IMG_EXTS])
    print(f'\nAugmented images dibuat: {aug_count}')
    print(f'Train images sebelum: {n_before} → sesudah: {n_after}')
````

### Sel 28

<!-- CELL type=markdown id=0c56e1f0 -->
````markdown
---
## 9. Pelatihan YOLOv8 From Scratch

- Train dari arsitektur YAML (tanpa bobot pralatih, `pretrained=False`).
- Early stopping (`patience`).
- Multi-seed loop untuk reproduktibilitas (FR-14).
- Hyperparameter tuning opsional (`RUN_TUNING=True`).
````

### Sel 29

<!-- CELL type=code id=32794d6a -->
````python
from ultralytics import YOLO

yaml_path = ROOT / 'data.yaml'
assert yaml_path.exists(), f'data.yaml tidak ditemukan di {yaml_path}'

results_all_seeds = {}

for seed in SEEDS:
    print(f'\n{"="*60}')
    print(f'Training with seed={seed}')
    print(f'{"="*60}')
    
    # Inisialisasi model dari YAML (bobot acak = from scratch)
    model = YOLO(MODEL_YAML)
    
    run_name = f'bromelia_{Path(MODEL_YAML).stem}_scratch_seed{seed}'
    
    results = model.train(
        data=str(yaml_path),
        imgsz=IMG_SIZE,
        epochs=EPOCHS,
        patience=PATIENCE,
        batch=BATCH,
        pretrained=False,
        seed=seed,
        deterministic=True,
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=True,
        verbose=True,
    )
    
    results_all_seeds[seed] = {
        'run_name': run_name,
        'best_pt': RUNS_DIR / run_name / 'weights' / 'best.pt',
    }
    
    print(f'Seed {seed} selesai. Best weights: {results_all_seeds[seed]["best_pt"]}')

print(f'\nSemua seed selesai: {list(results_all_seeds.keys())}')
````

### Sel 30

<!-- CELL type=code id=57bed163 -->
````python
# --- Opsional: Hyperparameter Tuning ---
if RUN_TUNING:
    print('Menjalankan hyperparameter tuning...')
    model_tune = YOLO(MODEL_YAML)
    tune_results = model_tune.tune(
        data=str(yaml_path),
        epochs=50,
        iterations=20,
        imgsz=IMG_SIZE,
        batch=BATCH,
        pretrained=False,
        seed=SEEDS[0],
        project=str(RUNS_DIR),
        name='bromelia_tune',
        exist_ok=True,
    )
    print('Tuning selesai. Cek runs/bromelia_tune/ untuk hasil.')
else:
    print('Hyperparameter tuning dilewati (RUN_TUNING=False).')
    print('Set RUN_TUNING=True di Bagian 1 untuk menjalankan.')
````

### Sel 31

<!-- CELL type=code id=df349510 -->
````python
# --- Visualisasi kurva pelatihan ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for seed, info in results_all_seeds.items():
    results_csv = RUNS_DIR / info['run_name'] / 'results.csv'
    if not results_csv.exists():
        print(f'WARNING: results.csv not found for seed {seed}')
        continue
    
    df_r = pd.read_csv(results_csv)
    df_r.columns = df_r.columns.str.strip()
    
    if 'train/box_loss' in df_r.columns:
        axes[0, 0].plot(df_r['train/box_loss'], label=f'seed={seed}')
    if 'train/cls_loss' in df_r.columns:
        axes[0, 1].plot(df_r['train/cls_loss'], label=f'seed={seed}')
    if 'metrics/mAP50(B)' in df_r.columns:
        axes[1, 0].plot(df_r['metrics/mAP50(B)'], label=f'seed={seed}')
    if 'metrics/mAP50-95(B)' in df_r.columns:
        axes[1, 1].plot(df_r['metrics/mAP50-95(B)'], label=f'seed={seed}')

axes[0, 0].set_title('Train Box Loss')
axes[0, 1].set_title('Train Class Loss')
axes[1, 0].set_title('Val mAP@0.5')
axes[1, 1].set_title('Val mAP@0.5:0.95')

for ax in axes.flat:
    ax.set_xlabel('Epoch')
    ax.grid(True, alpha=0.3)
    ax.legend()

plt.suptitle('Training Curves (Multi-Seed)', fontsize=14)
plt.tight_layout()
plt.savefig(REPORTS_DIR / 'training_curves.png', dpi=150, bbox_inches='tight')
plt.show()
print(f'Saved: {REPORTS_DIR / "training_curves.png"}')
````

### Sel 32

<!-- CELL type=code id=v13-031 -->
````python
# === 9.3 [v1.3] Pemilihan seed/model dari VALIDATION set (bukan test) ===
from ultralytics import YOLO

val_rows = []
for seed, info in results_all_seeds.items():
    if not Path(info['best_pt']).exists():
        print(f'WARNING: best.pt tidak ditemukan untuk seed {seed}')
        continue
    mv = YOLO(str(info['best_pt'])).val(data=str(yaml_path), split='val', imgsz=IMG_SIZE, batch=BATCH, verbose=False, plots=False)
    val_rows.append({'seed': seed, 'val_precision': float(mv.box.mp), 'val_recall': float(mv.box.mr),
                     'val_mAP50': float(mv.box.map50), 'val_mAP50_95': float(mv.box.map)})
df_val = pd.DataFrame(val_rows)
df_val.to_csv(REPORTS_DIR / 'validation_metrics.csv', index=False)
BEST_SEED_BY_VAL = int(df_val.loc[df_val['val_mAP50_95'].idxmax(), 'seed'])
print(df_val.round(4).to_string(index=False))
print(f'\nSeed terpilih (val mAP@0.5:0.95 tertinggi): {BEST_SEED_BY_VAL}')
print('Validation mean ± std:', {c: f"{df_val[c].mean():.4f} ± {df_val[c].std():.4f}" for c in df_val.columns if c != 'seed'})
````

### Sel 33

<!-- CELL type=markdown id=ba956fe2 -->
````markdown
---
## 10. Evaluasi pada Data Uji

- Evaluasi pada **test set** saja (dikunci, tidak dipakai untuk penyetelan).
- Metrik: Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95.
- Confusion matrix, metrik per kelas.
- Mean ± std dari multi-seed.

> **[v1.3]** Pemilihan seed/model memakai **validation set** (sel 9.3). Test set tetap dikunci: jangan dipakai untuk memilih model atau menyetel parameter. Evaluasi test per seed di bawah hanya untuk pelaporan mean ± std.
````

### Sel 34

<!-- CELL type=code id=c16dfaa4 -->
````python
from ultralytics import YOLO

yaml_path = ROOT / 'data.yaml'
all_metrics = []
per_class_metrics = defaultdict(list)
nc = 5 if UNDEFINED_AS_CLASS else 4

for seed, info in results_all_seeds.items():
    best_pt = info['best_pt']
    if not best_pt.exists():
        print(f'WARNING: best.pt not found for seed {seed}: {best_pt}')
        continue
    
    print(f'\nEvaluating seed={seed}: {best_pt}')
    model = YOLO(str(best_pt))
    metrics = model.val(
        data=str(yaml_path),
        split='test',
        imgsz=IMG_SIZE,
        batch=BATCH,
        verbose=False,
    )
    
    # Metrik agregat
    p, r = metrics.box.mp, metrics.box.mr
    f1 = 2 * (p * r) / (p + r + 1e-8)
    m = {
        'seed': seed,
        'precision': p,
        'recall': r,
        'f1': f1,
        'mAP50': metrics.box.map50,
        'mAP50_95': metrics.box.map,
    }
    all_metrics.append(m)
    print(f'  P={p:.4f}, R={r:.4f}, F1={f1:.4f}, '
          f'mAP@0.5={m["mAP50"]:.4f}, mAP@0.5:0.95={m["mAP50_95"]:.4f}')
    
    # Metrik per kelas
    for i in range(nc):
        if i < len(metrics.box.p):
            pi, ri = float(metrics.box.p[i]), float(metrics.box.r[i])
            per_class_metrics[ID_TO_NAME[i]].append({
                'seed': seed,
                'class': ID_TO_NAME[i],
                'precision': pi,
                'recall': ri,
                'f1': 2 * (pi * ri) / (pi + ri + 1e-8),
                'mAP50': float(metrics.box.ap50[i]),
                'mAP50_95': float(metrics.box.ap[i]),
            })

# --- Agregat: Mean ± Std ---
df_metrics = pd.DataFrame(all_metrics)

print(f'\n{"="*60}')
print('HASIL EVALUASI AGREGAT (Mean ± Std Multi-Seed)')
print(f'{"="*60}')
for col in ['precision', 'recall', 'f1', 'mAP50', 'mAP50_95']:
    mean_val = df_metrics[col].mean()
    std_val = df_metrics[col].std()
    print(f'  {col:>12s}: {mean_val:.4f} ± {std_val:.4f}')

df_metrics.to_csv(REPORTS_DIR / 'evaluation_metrics.csv', index=False)

# --- Per-kelas summary ---
print(f'\nMetrik Per Kelas (Mean ± Std):')
per_class_summary = []
for cls_name, mlist in per_class_metrics.items():
    df_c = pd.DataFrame(mlist)
    row_data = {'class': cls_name}
    for col in ['precision', 'recall', 'f1', 'mAP50', 'mAP50_95']:
        row_data[f'{col}_mean'] = df_c[col].mean()
        row_data[f'{col}_std'] = df_c[col].std()
    per_class_summary.append(row_data)

df_per_class = pd.DataFrame(per_class_summary)
print(df_per_class.to_string(index=False))
df_per_class.to_csv(REPORTS_DIR / 'per_class_metrics.csv', index=False)
print(f'\nSaved: {REPORTS_DIR / "evaluation_metrics.csv"}')
print(f'Saved: {REPORTS_DIR / "per_class_metrics.csv"}')
````

### Sel 35

<!-- CELL type=code id=13447063 -->
````python
# --- Confusion Matrix (Best Seed) ---
best_seed = BEST_SEED_BY_VAL   # [v1.3] dipilih dari validation set (sel 9.3), bukan dari test
best_seed_row = df_metrics.loc[df_metrics['seed'] == best_seed].iloc[0]
best_pt = results_all_seeds[best_seed]['best_pt']

print(f'Best seed: {best_seed} (mAP@0.5:0.95 = {best_seed_row["mAP50_95"]:.4f})')
print(f'Best weights: {best_pt}')

model_best = YOLO(str(best_pt))
metrics_best = model_best.val(
    data=str(yaml_path),
    split='test',
    imgsz=IMG_SIZE,
    batch=BATCH,
    project=str(RUNS_DIR),
    name='eval_test_best',
    exist_ok=True,
    plots=True,
)

# Salin confusion matrix ke reports
cm_src = RUNS_DIR / 'eval_test_best' / 'confusion_matrix.png'
cm_norm_src = RUNS_DIR / 'eval_test_best' / 'confusion_matrix_normalized.png'

for src, name in [(cm_src, 'confusion_matrix.png'), (cm_norm_src, 'confusion_matrix_normalized.png')]:
    if src.exists():
        shutil.copy2(str(src), str(REPORTS_DIR / name))
        img_cm = cv2.imread(str(src))
        plt.figure(figsize=(10, 8))
        plt.imshow(cv2.cvtColor(img_cm, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.title(name.replace('.png', '').replace('_', ' ').title())
        plt.show()
        print(f'Saved: {REPORTS_DIR / name}')
````

### Sel 36

<!-- CELL type=markdown id=425cfa15 -->
````markdown
---
## 11. Analisis Pengaruh Kondisi Lingkungan

Menjawab **rumusan masalah 3**: pengaruh variasi kondisi lingkungan terhadap kinerja deteksi dan klasifikasi.

Bandingkan metrik berdasarkan:
- Pencahayaan (pagi vs siang)
- Tingkat tumpang tindih (rendah / sedang / tinggi)
- Sudut pandang (top-down / side-view)

Menggunakan kolom `lighting`, `overlap`, `view` dari `metadata.csv`.

> **Catatan:** Kolom `view` dan `overlap` harus diisi manual terlebih dahulu.

> **[v1.3]** Sel di bawah memberi estimasi kasar (tanpa pencocokan IoU). Untuk angka yang dilaporkan di skripsi, pakai **sel 11b** (evaluator Ultralytics per kondisi) dengan skala tumpang tindih kuantitatif (rendah < 20%, sedang 20-50%, tinggi > 50%).
````

### Sel 37

<!-- CELL type=code id=f89f8d08 -->
````python
from ultralytics import YOLO

meta_path = ROOT / 'metadata.csv'
if not meta_path.exists():
    print('⚠ metadata.csv tidak ditemukan. Jalankan Bagian 5 terlebih dahulu.')
else:
    df_meta = pd.read_csv(meta_path)
    df_test_meta = df_meta[df_meta['split'] == 'test'].copy()
    
    # Load best model
    best_seed = BEST_SEED_BY_VAL   # [v1.3] dari validation set
    DATASET_INDEX = build_dataset_index()   # [v1.3] pencocokan nama berkas ekspor Roboflow
    best_pt = results_all_seeds[best_seed]['best_pt']
    model_env = YOLO(str(best_pt))
    
    def evaluate_condition_subset(subset_df, model, conf_threshold=0.25):
        """
        Jalankan prediksi pada subset citra dan hitung statistik deteksi.
        Mencocokkan prediksi dengan ground truth label.
        """
        if len(subset_df) == 0:
            return None
        
        tp, fp, fn = 0, 0, 0
        total_conf = []
        
        for _, row in subset_df.iterrows():
            # [v1.3] nama berkas hasil ekspor Roboflow berbeda (sufiks _jpg.rf.<hash>); cocokkan lewat kunci kanonik
            _hit = DATASET_INDEX.get(canon_key(row['filename']))
            if _hit is None or _hit[0] != 'test':
                continue
            test_img, test_lbl = _hit[1], _hit[2]
            
            # Ground truth
            gt_labels = read_yolo_labels(test_lbl)
            n_gt = len(gt_labels)
            
            # Prediksi
            preds = model.predict(str(test_img), imgsz=IMG_SIZE, conf=conf_threshold, verbose=False)
            pred_boxes = preds[0].boxes
            n_pred = len(pred_boxes)
            
            if n_pred > 0:
                confs = pred_boxes.conf.cpu().numpy()
                total_conf.extend(confs.tolist())
            
            # Estimasi sederhana TP/FP/FN berdasarkan jumlah
            matched = min(n_gt, n_pred)
            tp += matched
            fp += max(0, n_pred - n_gt)
            fn += max(0, n_gt - n_pred)
        
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * (precision * recall) / (precision + recall + 1e-8)
        avg_conf = float(np.mean(total_conf)) if total_conf else 0.0
        
        return {
            'n_images': len(subset_df),
            'n_gt': tp + fn,
            'n_pred': tp + fp,
            'tp': tp, 'fp': fp, 'fn': fn,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'avg_confidence': avg_conf,
        }
    
    condition_results = []
    
    # === Analisis Pencahayaan ===
    print('=== Analisis Pencahayaan (Pagi vs Siang) ===')
    for lighting in ['pagi', 'siang']:
        subset = df_test_meta[df_test_meta['lighting'] == lighting]
        result = evaluate_condition_subset(subset, model_env)
        if result:
            result.update({'condition': 'lighting', 'value': lighting})
            condition_results.append(result)
            print(f'  {lighting}: {result["n_images"]} imgs, '
                  f'P={result["precision"]:.3f}, R={result["recall"]:.3f}, '
                  f'F1={result["f1"]:.3f}, conf={result["avg_confidence"]:.3f}')
    
    # === Analisis Tumpang Tindih ===
    print('\n=== Analisis Tumpang Tindih ===')
    has_overlap_data = df_test_meta['overlap'].notna() & (df_test_meta['overlap'] != '')
    if has_overlap_data.any():
        for overlap_val in ['rendah', 'sedang', 'tinggi']:
            subset = df_test_meta[df_test_meta['overlap'] == overlap_val]
            result = evaluate_condition_subset(subset, model_env)
            if result:
                result.update({'condition': 'overlap', 'value': overlap_val})
                condition_results.append(result)
                print(f'  {overlap_val}: {result["n_images"]} imgs, '
                      f'P={result["precision"]:.3f}, R={result["recall"]:.3f}, '
                      f'F1={result["f1"]:.3f}, conf={result["avg_confidence"]:.3f}')
    else:
        print('  ⚠ Kolom "overlap" pada metadata.csv belum diisi.')
    
    # === Analisis Sudut Pandang ===
    print('\n=== Analisis Sudut Pandang ===')
    has_view_data = df_test_meta['view'].notna() & (df_test_meta['view'] != '')
    if has_view_data.any():
        for view_val in ['top-down', 'side-view']:
            subset = df_test_meta[df_test_meta['view'] == view_val]
            result = evaluate_condition_subset(subset, model_env)
            if result:
                result.update({'condition': 'view', 'value': view_val})
                condition_results.append(result)
                print(f'  {view_val}: {result["n_images"]} imgs, '
                      f'P={result["precision"]:.3f}, R={result["recall"]:.3f}, '
                      f'F1={result["f1"]:.3f}, conf={result["avg_confidence"]:.3f}')
    else:
        print('  ⚠ Kolom "view" pada metadata.csv belum diisi.')
    
    # Simpan hasil
    if condition_results:
        df_cond = pd.DataFrame(condition_results)
        df_cond.to_csv(REPORTS_DIR / 'condition_analysis.csv', index=False)
        print(f'\nSaved: {REPORTS_DIR / "condition_analysis.csv"}')
        
        # Visualisasi
        conditions_present = df_cond['condition'].unique()
        n_cond = len(conditions_present)
        fig, axes = plt.subplots(1, n_cond, figsize=(5 * n_cond, 5))
        if n_cond == 1:
            axes = [axes]
        
        for i, cond in enumerate(conditions_present):
            subset = df_cond[df_cond['condition'] == cond]
            x = subset['value'].tolist()
            
            x_pos = range(len(x))
            width = 0.25
            axes[i].bar([p - width for p in x_pos], subset['precision'], width, label='Precision', alpha=0.8)
            axes[i].bar(x_pos, subset['recall'], width, label='Recall', alpha=0.8)
            axes[i].bar([p + width for p in x_pos], subset['f1'], width, label='F1', alpha=0.8)
            
            axes[i].set_xticks(x_pos)
            axes[i].set_xticklabels(x)
            axes[i].set_title(f'Metrik per {cond.title()}')
            axes[i].set_ylabel('Score')
            axes[i].set_ylim(0, 1)
            axes[i].legend(fontsize=8)
            axes[i].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / 'condition_analysis.png', dpi=150, bbox_inches='tight')
        plt.show()
        print(f'Saved: {REPORTS_DIR / "condition_analysis.png"}')
    else:
        print('\nTidak ada data kondisi untuk dianalisis.')
````

### Sel 38

<!-- CELL type=markdown id=v13-037 -->
````markdown
## 11b. [v1.3] Evaluasi per Kondisi dengan Pencocokan IoU
Memakai evaluator Ultralytics (`model.val`) pada subset **test** per kondisi (pencahayaan, tumpang tindih, sudut), sehingga Precision/Recall/mAP dihitung dengan pencocokan IoU dan kelas yang baku. Subset dengan < 20 citra ditandai eksploratori. Angka dari sel ini yang dilaporkan di skripsi (rumusan masalah 3).
````

### Sel 39

<!-- CELL type=code id=v13-038 -->
````python
from ultralytics import YOLO

if 'BEST_SEED_BY_VAL' not in globals():
    print('Jalankan sel 9.3 terlebih dahulu.')
else:
    _meta = pd.read_csv(ROOT / 'metadata.csv')
    _meta = _meta[_meta['split'] == 'test'].copy()
    _idx = build_dataset_index()
    _meta['img'] = _meta['filename'].map(lambda f: (str(_idx[canon_key(f)][1].resolve()) if canon_key(f) in _idx and _idx[canon_key(f)][0] == 'test' else None))
    _meta = _meta.dropna(subset=['img'])
    _names = yaml.safe_load(open(ROOT / 'data.yaml'))['names']
    _best = results_all_seeds[BEST_SEED_BY_VAL]['best_pt']
    _sub = REPORTS_DIR / 'subsets'
    _sub.mkdir(exist_ok=True)
    _rows = []
    for col in ['lighting', 'overlap', 'view']:
        for val in sorted(v for v in _meta[col].dropna().unique() if str(v) not in ('', 'unknown')):
            d = _meta[_meta[col] == val]
            txt = _sub / f'test_{col}_{val}.txt'
            txt.write_text('\n'.join(d['img']) + '\n')
            ycfg = _sub / f'cond_{col}_{val}.yaml'
            ycfg.write_text(yaml.safe_dump({'path': str(_sub.resolve()), 'train': str(txt.resolve()), 'val': str(txt.resolve()),
                                            'test': str(txt.resolve()), 'nc': len(_names), 'names': _names}))
            m = YOLO(str(_best)).val(data=str(ycfg), split='test', imgsz=IMG_SIZE, batch=BATCH, verbose=False, plots=False)
            _rows.append({'kondisi': col, 'nilai': val, 'n_citra': len(d), 'precision': float(m.box.mp), 'recall': float(m.box.mr),
                          'mAP50': float(m.box.map50), 'mAP50_95': float(m.box.map),
                          'catatan': 'eksploratori (n<20)' if len(d) < 20 else ''})
    df_cond_iou = pd.DataFrame(_rows)
    if df_cond_iou.empty:
        print('Tidak ada subset kondisi. Pastikan sel 7.4 sudah mengisi overlap dan kolom view diisi bila ingin dianalisis.')
    else:
        df_cond_iou.to_csv(REPORTS_DIR / 'condition_analysis_iou.csv', index=False)
        print(df_cond_iou.round(4).to_string(index=False))
````

### Sel 40

<!-- CELL type=markdown id=b680899a -->
````markdown
---
## 12. Analisis Kesalahan

- Confusion matrix deep dive.
- Pasangan kelas paling sering tertukar.
- Galeri visual: false positives, false negatives, misclassifications.
````

### Sel 41

<!-- CELL type=code id=5c8abf9c -->
````python
from ultralytics import YOLO

# Load best model
best_seed = BEST_SEED_BY_VAL   # [v1.3] dari validation set
best_pt = results_all_seeds[best_seed]['best_pt']
model_err = YOLO(str(best_pt))

nc = 5 if UNDEFINED_AS_CLASS else 4

test_img_dir = DATASET_DIR / 'images' / 'test'
test_lbl_dir = DATASET_DIR / 'labels' / 'test'

if test_img_dir.exists() and len(list(test_img_dir.glob('*'))) > 0:
    test_images = sorted([f for f in test_img_dir.iterdir() if f.suffix.lower() in IMG_EXTS])
    
    errors = []  # {image, gt_class, pred_class, confidence, type}
    
    for img_file in tqdm(test_images, desc='Analyzing errors'):
        lbl_file = test_lbl_dir / (img_file.stem + '.txt')
        gt_labels = read_yolo_labels(lbl_file)
        gt_classes = [int(l[0]) for l in gt_labels]
        
        preds = model_err.predict(str(img_file), imgsz=IMG_SIZE, verbose=False)
        pred_boxes = preds[0].boxes
        pred_classes = pred_boxes.cls.cpu().numpy().astype(int).tolist() if len(pred_boxes) > 0 else []
        pred_confs = pred_boxes.conf.cpu().numpy().tolist() if len(pred_boxes) > 0 else []
        
        # False negatives: GT classes tidak terdeteksi
        for gc in gt_classes:
            if gc not in pred_classes:
                errors.append({
                    'image': img_file.name,
                    'gt_class': ID_TO_NAME.get(gc, str(gc)),
                    'pred_class': 'MISSED',
                    'confidence': 0,
                    'type': 'false_negative',
                })
        
        # False positives / misclassifications
        for pc, conf in zip(pred_classes, pred_confs):
            if pc not in gt_classes:
                err_type = 'false_positive' if len(gt_classes) == 0 else 'misclassification'
                errors.append({
                    'image': img_file.name,
                    'gt_class': ID_TO_NAME.get(gt_classes[0], 'background') if gt_classes else 'background',
                    'pred_class': ID_TO_NAME.get(pc, str(pc)),
                    'confidence': conf,
                    'type': err_type,
                })
    
    df_errors = pd.DataFrame(errors)
    
    # --- Pasangan kelas paling sering tertukar ---
    print('\n=== Pasangan Kelas Paling Sering Tertukar ===')
    if len(df_errors) > 0:
        misclass = df_errors[df_errors['type'] == 'misclassification']
        if len(misclass) > 0:
            pair_counts = misclass.groupby(['gt_class', 'pred_class']).size().sort_values(ascending=False)
            print(pair_counts.head(10).to_string())
        else:
            print('Tidak ada misclassification ditemukan.')
        
        print(f'\nTotal errors: {len(df_errors)}')
        print(df_errors['type'].value_counts().to_string())
    else:
        print('Tidak ada error ditemukan.')
    
    df_errors.to_csv(REPORTS_DIR / 'error_analysis.csv', index=False)
    print(f'\nSaved: {REPORTS_DIR / "error_analysis.csv"}')
else:
    df_errors = pd.DataFrame()
    print('⚠ Test images tidak ditemukan. Selesaikan langkah sebelumnya.')
````

### Sel 42

<!-- CELL type=code id=459bb1c2 -->
````python
# --- Galeri Visual Error ---
if len(df_errors) > 0:
    for err_type in ['false_positive', 'false_negative', 'misclassification']:
        subset = df_errors[df_errors['type'] == err_type].head(8)
        if len(subset) == 0:
            continue
        
        n_show = min(len(subset), 8)
        cols = min(n_show, 4)
        rows = (n_show + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        if rows == 1 and cols == 1:
            axes = np.array([axes])
        axes = np.atleast_2d(axes)
        
        for i, (_, err_row) in enumerate(subset.iterrows()):
            r, c = i // cols, i % cols
            img_path = test_img_dir / err_row['image']
            if img_path.exists():
                img = cv2.imread(str(img_path))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                axes[r, c].imshow(img)
            axes[r, c].set_title(
                f"GT: {err_row['gt_class']}\nPred: {err_row['pred_class']}\nConf: {err_row['confidence']:.2f}",
                fontsize=8
            )
            axes[r, c].axis('off')
        
        # Sembunyikan axes yang tidak terpakai
        for i in range(n_show, rows * cols):
            r, c = i // cols, i % cols
            axes[r, c].axis('off')
        
        plt.suptitle(f'Error Gallery: {err_type.replace("_", " ").title()}', fontsize=12)
        plt.tight_layout()
        gallery_path = REPORTS_DIR / f'error_gallery_{err_type}.png'
        plt.savefig(gallery_path, dpi=150, bbox_inches='tight')
        plt.show()
        print(f'Saved: {gallery_path}')
else:
    print('Tidak ada error untuk divisualisasi.')
````

### Sel 43

<!-- CELL type=markdown id=0f4e0d64 -->
````markdown
---
## 13. Inferensi pada Citra Baru

- Load model terbaik (`best.pt`).
- Jalankan inferensi pada citra baru.
- Visualisasi bounding box dengan label dan skor keyakinan.
````

### Sel 44

<!-- CELL type=code id=fc3b8b6e -->
````python
from ultralytics import YOLO

# Load best model
best_seed = BEST_SEED_BY_VAL   # [v1.3] dari validation set
best_pt = results_all_seeds[best_seed]['best_pt']

print(f'Loading best model: {best_pt}')
model_infer = YOLO(str(best_pt))

# Warna per kelas
COLORS = [
    (0, 255, 0),    # hijau  - N. punctatissima (Polkadot)
    (0, 0, 255),    # merah  - N. johannis (Hijau)
    (255, 0, 0),    # biru   - V. carinata (Ekor Naga)
    (255, 255, 0),  # cyan   - N. carolinae (Tricolor)
    (0, 255, 255),  # kuning - Tidak Terdefinisi
]


def run_inference(image_path, conf_threshold=0.25):
    """
    Jalankan inferensi pada satu citra dan visualisasikan hasilnya.
    Returns: (img_with_boxes, prediction_result) atau None jika gagal.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        print(f'ERROR: Tidak dapat membaca {image_path}')
        return None
    
    results = model_infer.predict(
        str(image_path),
        imgsz=IMG_SIZE,
        conf=conf_threshold,
        verbose=False,
    )
    
    result = results[0]
    img_draw = img.copy()
    
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        cls_id = int(box.cls[0].cpu().numpy())
        conf = float(box.conf[0].cpu().numpy())
        cls_name = ID_TO_NAME.get(cls_id, f'class_{cls_id}')
        color = COLORS[cls_id % len(COLORS)]
        
        cv2.rectangle(img_draw, (x1, y1), (x2, y2), color, 2)
        _common = COMMON_NAMES.get(cls_id, [])
        label = (f'{cls_name} ({_common[0]}) {conf:.2f}' if (SHOW_COMMON_NAME and _common) else f'{cls_name} {conf:.2f}')   # [v1.4]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img_draw, (x1, y1 - th - 8), (x1 + tw, y1), color, -1)
        cv2.putText(img_draw, label, (x1, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return img_draw, result


# --- Inferensi pada sampel dari test set ---
test_img_dir = DATASET_DIR / 'images' / 'test'
if test_img_dir.exists() and len(list(test_img_dir.glob('*'))) > 0:
    sample_images = sorted([f for f in test_img_dir.iterdir() if f.suffix.lower() in IMG_EXTS])[:6]
    
    n_samples = len(sample_images)
    cols = min(n_samples, 3)
    rows = (n_samples + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 6 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = np.atleast_2d(axes)
    
    for i, img_path in enumerate(sample_images):
        r, c = i // cols, i % cols
        result = run_inference(img_path)
        if result is not None:
            img_draw, pred = result
            axes[r, c].imshow(cv2.cvtColor(img_draw, cv2.COLOR_BGR2RGB))
            n_det = len(pred.boxes)
            axes[r, c].set_title(f'{img_path.name}\n{n_det} detections', fontsize=9)
        axes[r, c].axis('off')
    
    # Sembunyikan axes kosong
    for i in range(n_samples, rows * cols):
        r, c = i // cols, i % cols
        axes[r, c].axis('off')
    
    plt.suptitle('Inference Results — Sample Test Images', fontsize=14)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / 'inference_samples.png', dpi=150, bbox_inches='tight')
    plt.show()
    print(f'Saved: {REPORTS_DIR / "inference_samples.png"}')
else:
    print('⚠ Test images tidak ditemukan. Selesaikan penyusunan dataset terlebih dahulu.')

print()
print('=' * 60)
print('Untuk inferensi pada citra baru:')
print('  img_result, pred = run_inference("path/to/your/image.jpg")')
print('  plt.imshow(cv2.cvtColor(img_result, cv2.COLOR_BGR2RGB))')
print('  plt.axis("off")')
print('  plt.show()')
print('=' * 60)
````

### Sel 45

<!-- CELL type=markdown id=v13-044 -->
````markdown
---
## 14. Ekspor TFLite untuk Android **[D3]**
Hanya bila prototipe Android disetujui pembimbing. Menghasilkan `.tflite` dan `labels.txt` di `export_android/` dan menguji kesamaan prediksi `.pt` vs `.tflite` pada citra validation. Aplikasi Android dikerjakan terpisah (Kotlin, CameraX). Jalankan di Colab/Linux; ekspor TFLite memasang TensorFlow otomatis. Aktifkan dengan `RUN_EXPORT_TFLITE = True` di sel 1.3b.
````

### Sel 46

<!-- CELL type=code id=v13-045 -->
````python
from ultralytics import YOLO

if RUN_EXPORT_TFLITE:
    _out = ROOT / 'export_android'
    _out.mkdir(exist_ok=True)
    _nc = 5 if UNDEFINED_AS_CLASS else 4
    (_out / 'labels.txt').write_text('\n'.join(ID_TO_NAME[i] for i in range(_nc)) + '\n', encoding='utf-8')
    # [v1.4] Tampilan nama ganda untuk aplikasi: nama latin + nama pedagang/botani Indonesia
    (_out / 'labels_display.txt').write_text('\n'.join(DISPLAY_NAMES[i] for i in range(_nc)) + '\n', encoding='utf-8')
    (_out / 'species_info.json').write_text(json.dumps(
        [{'id': i, 'latin': ID_TO_NAME[i], 'common_names': COMMON_NAMES.get(i, [])} for i in range(_nc)],
        ensure_ascii=False, indent=2), encoding='utf-8')
    _pt = YOLO(str(results_all_seeds[BEST_SEED_BY_VAL]['best_pt']))
    _exp = Path(_pt.export(format='tflite', imgsz=IMG_SIZE, half=True))
    if _exp.is_dir():
        _exp = sorted(_exp.rglob('*.tflite'))[0]
    _dst = _out / _exp.name
    _dst.write_bytes(_exp.read_bytes())
    print('TFLite:', _dst, '| labels:', _out / 'labels.txt')
    _imgs = sorted(f for f in (DATASET_DIR / 'images' / 'val').glob('*') if f.suffix.lower() in IMG_EXTS and '_aug_' not in f.stem)[:30]
    _tf = YOLO(str(_dst), task='detect')
    _same = 0
    for p in _imgs:
        a = _pt.predict(str(p), imgsz=IMG_SIZE, conf=0.25, verbose=False)[0]
        b = _tf.predict(str(p), imgsz=IMG_SIZE, conf=0.25, verbose=False)[0]
        ca = int(a.boxes.cls[a.boxes.conf.argmax()]) if len(a.boxes) else -1
        cb = int(b.boxes.cls[b.boxes.conf.argmax()]) if len(b.boxes) else -1
        _same += int(ca == cb)
    if _imgs:
        print(f'Kesamaan kelas teratas .pt vs .tflite: {_same}/{len(_imgs)} ({_same/len(_imgs):.0%}). Bila < ~95%, coba half=False.')
else:
    print('Ekspor TFLite dilewati (RUN_EXPORT_TFLITE=False).')
````

### Sel 47

<!-- CELL type=markdown id=v14-cn0 -->
````markdown
## 14b. [v1.4] Tabel Nama Kelas (nama latin + nama umum)
Menyimpan `reports/class_names.csv` untuk dilampirkan di skripsi dan dipakai sebagai rujukan nama tampilan (FR-22).
````

### Sel 48

<!-- CELL type=code id=v14-cn1 -->
````python
df_class_names = pd.DataFrame([{
    'id': cid, 'nama_latin': cname, 'nama_umum': ' / '.join(COMMON_NAMES.get(cid, [])),
    'folder_raw': next((f for f, (i, _) in CLASS_MAP.items() if i == cid), '')
} for cid, cname, _ in CLASS_DEFINITIONS])
df_class_names.to_csv(REPORTS_DIR / 'class_names.csv', index=False)
print(df_class_names.to_string(index=False))
````


---

## Lampiran C. Skrip Pembangun `build_notebook.py`

Simpan sebagai `build_notebook.py` di folder yang sama dengan `PRD.md`, lalu jalankan `python build_notebook.py PRD.md main.ipynb`. Skrip membaca semua sel pada Lampiran B dan menulis notebook tanpa mengubah isi sel.

```python
#!/usr/bin/env python3
"""Bangun main.ipynb dari Lampiran B pada PRD.md.
Pemakaian: python build_notebook.py PRD.md main.ipynb"""
import json
import re
import sys

FENCE = "`" * 4
args = sys.argv[1:]
src_path = args[0] if len(args) > 0 else "PRD.md"
out_path = args[1] if len(args) > 1 else "main.ipynb"

text = open(src_path, encoding="utf-8").read()
start = text.index("\n## Lampiran B. Kode Lengkap")
end = text.find("\n## Lampiran C.", start)
section = text[start:end if end != -1 else len(text)]

pattern = re.compile(
    r"<!-- CELL type=(markdown|code) id=(\S+) -->\n" + FENCE + r"[a-z]*\n(.*?)\n" + FENCE,
    re.S,
)
cells = []
for cell_type, cell_id, body in pattern.findall(section):
    cell = {"cell_type": cell_type, "metadata": {}, "id": cell_id,
            "source": body.splitlines(keepends=True)}
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    cells.append(cell)

ids = [c["id"] for c in cells]
assert cells, "Tidak ada sel ditemukan pada Lampiran B"
assert len(ids) == len(set(ids)), "ID sel ganda"

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)
print(f"{len(cells)} sel ditulis ke {out_path}")
```
