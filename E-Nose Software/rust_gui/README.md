# E-Nose Signal Processing

Workstation SPS untuk Teknik Instrumentasi ITS. Jendela Windows, kontrol, navigasi, tabel, dan grafik interaktif berjalan di Rust dengan eframe/egui. Worker Python persisten menerima permintaan JSON lewat stdin dan mengirim hasil lewat stdout. Semua analisis sinyal, pemodelan, validasi, dan ekspor dikerjakan di Python.

## Menjalankan aplikasi

Untuk menjalankan paket Windows, lihat [panduan aplikasi](../README.md#menjalankan-aplikasi-di-windows). Kode antarmuka ada di [src](src/) dan worker ada di [folder Python](../python/).

## Dataset eksternal

Buka **Tambah dataset → Impor CSV / XLSX…** atau tekan **Ctrl+O**. Kamu bisa memilih beberapa file. Aplikasi menyalin data yang berhasil dibaca ke `external_data/`, lalu membukanya di **Dataset Explorer**. File yang sama akan dikenali saat diimpor ulang.

- Baris pertama berisi nama kolom. Setiap rekaman memerlukan minimal tiga baris nilai dan satu kanal numerik.
- Gunakan `time_s`, `time_min`, `timestamp` berformat tanggal/waktu, atau `voltage_V` untuk menyatakan sumbu fisik. Berkas tanpa kolom sumbu memakai indeks sampel. Analisis frekuensi memerlukan sumbu yang seragam.
- Tiap sheet Excel yang valid menjadi rekaman. Tambahkan kolom `recording` bila satu tabel berisi beberapa rekaman. Detail impor menampilkan file, sheet, atau rekaman yang perlu diperiksa.
- **PCA Visualization** tersedia untuk dataset eksternal dengan beberapa rekaman. Analisis lintas rekaman memakai satuan sumbu dari rekaman yang dipilih.

## Perbandingan dan satuan

- **Digital Filter Lab** menampilkan raw, cleaned, filtered, residual, dan metrik. Tingkat roughness serta perubahan puncak dan AUC masuk skor rekomendasi yang lebih baik ketika nilainya lebih kecil. Respons frekuensi ditampilkan untuk filter LTI pada sumbu seragam. Filter nonlinear menampilkan deviasi lokal.
- **Data Quality** menampilkan hitungan invalid, saturasi, spike, titik direkonstruksi, kanal quasi-constant, *sample-and-hold*, dan keteraturan sumbu. Fase dapat ditandai lewat indeks sampel. Marker fase aktif saat awal paparan dan awal pemulihan diisi.
- **Frequency Analysis** memisahkan resolusi fisik rekaman dan jarak bin FFT. Parseval diperiksa pada sinyal berjendela dengan normalisasi DFT yang sama. NH₃/H₂ memakai cycles/sample dan Staircase memakai cycles/V. STFT waktu dinonaktifkan untuk Staircase. Fruit mempertahankan aliran asinkron dan menyediakan fusi fitur berdasarkan identitas objek serta label yang sama.
- **PCA Visualization** menampilkan skor PC1–PC2, scree plot, variansi, dan loadings. **Drift Compensation** memakai grup bahan, konsentrasi, dan ulangan yang terpisah untuk kalibrasi dan evaluasi held-out. **Classification & Reg.** memakai GroupKFold dengan penskalaan per lipatan dan pembanding permutasi label latih.
- Untuk Beef, target TVC dihitung per segmen 30 sampel dengan pengelompokan per sheet. Untuk Pork, kode asli tetap disimpan. Berkas dengan interval yang belum terverifikasi memakai indeks sampel dan analisis multivariat memakai kohort dengan satuan sumbu yang sama.

## Build dan uji dari source

Ikuti [panduan build dan pengujian](../README.md#build-dan-uji-dari-source) dari direktori `E-Nose Software`. Pada mode pengembangan, GUI menjalankan `../python/worker.py` melalui Python di `../.venv`.

Rujukan yang digunakan meliputi Modul SPS Lanjut Pengolahan Sinyal E‑Nose, halaman PDF 16–35 tentang pengolahan sinyal dan analisis multivariat, serta SPS 160 Slide Akademik, halaman 100, 120, dan 151 untuk Parseval.
