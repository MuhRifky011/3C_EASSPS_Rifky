#Tugas EAS Sistem Pengolahan Signal


# E-Nose Signal Processing
## Nama: Muhammad Rifky Assya'bani Asri
## NRP: 2042251011
## Kls: 3C

E-Nose Signal Processing adalah aplikasi desktop Windows untuk mengolah dan menganalisis sinyal sensor *electronic nose* (E-Nose). Aplikasi ini dibuat untuk mata kuliah Sistem Pengolahan Sinyal di Teknik Instrumentasi ITS. Pengguna dapat memeriksa kualitas sinyal, menerapkan filter digital, membandingkan kurva sebelum dan sesudah pemrosesan, serta mengekspor hasil untuk laporan.

![Tampilan utama E-Nose Signal Processing](Laporan/Screenshoot/01-overview.png)

## Cara menjalankan di Windows

1. Clone repo ini atau pilih **Code → Download ZIP**, lalu ekstrak seluruh isinya.
2. Buka folder **E-Nose Software** dan klik dua kali **E-Nose Signal Processing.exe**.
3. Pilih **Tambah dataset → Impor CSV / XLSX**, lalu pilih file pengukuran dari komputer.
4. Pilih rekaman, kanal sensor, dan metode yang ingin dipakai. Klik **Jalankan analisis** untuk melihat hasilnya.

Aplikasi menggunakan dataset yang bisa di impor. Jika saat pertama dibuka muncul pesan `Datasets.zip tidak ditemukan`, lanjutkan melalui menu **Tambah dataset**.

## Format dataset eksternal

Gunakan file `.csv` atau `.xlsx` dengan nama kolom pada baris pertama. Setiap rekaman perlu minimal tiga baris sampel dan satu kanal sensor numerik. Pada Excel, setiap sheet yang valid dibaca sebagai satu rekaman.

Contoh CSV dengan waktu dalam detik dan dua kanal sensor:

```csv
time_s,Sensor_A,Sensor_B
0,1.24,0.87
1,1.31,0.92
2,1.28,0.95
3,1.36,1.02
```

Kolom `time_s` menyatakan waktu dalam detik. Jika file tidak memiliki kolom sumbu, aplikasi menggunakan indeks sampel.

## Cara kerja aplikasi

```mermaid
flowchart LR
    A["Impor CSV atau XLSX"] --> B["Pilih rekaman dan kanal"]
    B --> C["Atur metode dan parameter"]
    C --> D["Audit dan olah sinyal"]
    D --> E["Tinjau grafik dan tabel"]
    E --> F["Ekspor hasil"]
```

Antarmuka **Rust** menangani kontrol, navigasi, grafik, dan tabel. **Worker Python** berjalan secara lokal untuk membaca data, memeriksa kualitas sinyal, menjalankan metode pengolahan, dan menyiapkan hasil ekspor.

| Menu | Fungsi |
| --- | --- |
| **Dataset Explorer** dan **Data Quality** | Melihat rekaman, kanal, sumbu, dan temuan saat audit data |
| **Signal Operations** dan **Convolution Lab** | Melakukan operasi sinyal dan menguji konvolusi |
| **Digital Filter Lab** | Menerapkan filter seperti Moving Average, Gaussian, Median, dan Hampel, lalu membandingkan kurva Raw, Cleaned, dan Filtered |
| **Frequency Analysis** | Menganalisis spektrum dengan metode yang sesuai dengan sumbu data |
| **Feature Analysis** dan **PCA Visualization** | Menghitung fitur sinyal dan memvisualisasikan komponen utama pada dataset yang memenuhi syarat |
| **Export Results** | Menyimpan CSV, grafik PNG dan SVG, serta ringkasan JSON |

## Contoh hasil pengujian

Laporan menggunakan Median Filter dengan jendela **21 sampel**. Pada contoh Beef MQ135, kekasaran sinyal turun **77,1%** dari kurva **Cleaned** ke **Filtered** pada 2.220 sampel. Angka tersebut menunjukkan perubahan fluktuasi lokal sinyal.

[Grafik uji Beef](Laporan/Screenshoot/02-beef-mq135-median.png) · [CSV hasil Beef](Hasil/Beef-MQ135/processed.csv) · [PDF laporan lengkap](Laporan/Laporan-E-Nose-Median-Filter.pdf)

## Isi repo

| Folder | Isi |
| --- | --- |
| [E-Nose Software](E-Nose%20Software/) | EXE, worker Python, runtime, konfigurasi, dan panduan aplikasi |
| [Hasil](Hasil/) | Contoh CSV olahan, ringkasan pengujian, dan grafik ekspor |
| [Laporan](Laporan/) | PDF laporan, sumber LaTeX, dan tangkapan layar |
