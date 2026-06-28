# Aplikasi Prediksi Pagu Kas Harian Outlet

Aplikasi pendukung skripsi:

> "Analisis Algoritma LSTM untuk Prediksi Pagu Kas Harian Outlet
> (Studi Kasus: BNI Cabang Tebet)"
> Aditya Rafi Pratama - 221011401455 - Teknik Informatika UNPAM

Aplikasi ini adalah **alat bantu pengambilan keputusan ORDER/REMISE kas
cabang**. Inti penelitian skripsi ada pada analisis model LSTM yang
dilatih dan dievaluasi secara terpisah; aplikasi ini bukan "sistem
cerdas" — ia hanya membaca hasil prediksi yang sudah dihitung sebelumnya
dan menerapkan rumus keputusan kas.

## Mengapa training LSTM dilakukan di Colab, bukan di aplikasi?

Aplikasi ini **tidak menyertakan TensorFlow/Keras** karena laptop yang
digunakan untuk pengembangan memiliki RAM terbatas (8GB) dan tidak
sanggup menjalankan TensorFlow bersamaan dengan GUI tanpa crash. Karena
itu:

1. Training dan inferensi model LSTM dilakukan di Google Colab.
2. Hasil prediksi diekspor ke file `prediksi_lstm.csv`.
3. Aplikasi ini hanya **membaca** file CSV tersebut — tidak ada
   ketergantungan pada TensorFlow di `requirements.txt`.

## Instalasi

```bash
pip install -r requirements.txt
```

(Isi `requirements.txt` hanya `ttkbootstrap`, tanpa tensorflow.)

## Menjalankan aplikasi

```bash
python AplikasiPrediksiPaguBNI.py
```

## Menjalankan self-test (tanpa GUI)

```bash
python AplikasiPrediksiPaguBNI.py --test
```

Self-test memverifikasi rumus keputusan kas dan parser angka tanpa
membuka jendela GUI (sehingga bisa dijalankan walau `ttkbootstrap`
belum terpasang).

## Menyiapkan `prediksi_lstm.csv`

Letakkan file `prediksi_lstm.csv` di folder yang sama dengan
`AplikasiPrediksiPaguBNI.py`. Format kolom:

| Kolom         | Tipe          | Keterangan                                   |
|---------------|---------------|-----------------------------------------------|
| `tanggal`     | `YYYY-MM-DD`  | Tanggal data                                  |
| `pagu_aktual` | rupiah        | Kosongkan untuk baris prediksi masa depan     |
| `prediksi_lstm` | rupiah      | Hasil prediksi dari model LSTM (dari Colab)    |

Baris dengan `pagu_aktual` kosong dianggap sebagai prediksi "besok".

## Definisi istilah

- **Pagu kas**: kas yang harus tersedia di cabang.
- **Pagu buka**: kas di pagi hari saat cabang buka. Inilah yang
  diprediksi oleh model LSTM; nilainya berubah setiap hari.
- **Target**: posisi kas cabang yang ingin dicapai (default Rp 12,3 M).
- **Kas hari ini**: posisi kas fisik nyata cabang saat ini (bukan
  prediksi).

## Rumus keputusan ORDER/REMISE

```
hasil = prediksi_pagu_buka_besok + (target - kas_hari_ini)

hasil > toleransi    -> ORDER  sebesar hasil
hasil < -toleransi   -> REMISE sebesar |hasil|
|hasil| <= toleransi -> TIDAK ADA tindakan
```

- Toleransi default: Rp 1.000.000.000 (dapat dikonfigurasi di UI).
- Target default: Rp 12.300.000.000.

Contoh: prediksi Rp 12.500.000.000, kas Rp 9.300.000.000,
target Rp 12.300.000.000 -> hasil Rp 15.500.000.000 -> **ORDER**.

## Akurasi model (disampaikan apa adanya)

- MAPE LSTM: 12,47%
- MAPE MA3 (moving average 3 hari): 16,41%
- R2 LSTM: sekitar -0,02 (negatif)

R2 yang negatif menunjukkan model belum lebih baik dari rata-rata
sederhana pada data ini. Akurasi terbatas karena jumlah data historis
relatif kecil (353 hari) dan adanya outlier pada pagu kas harian.
Angka-angka ini tidak dipoles dan ditampilkan langsung di tab
"Prediksi & Akurasi".

## Struktur kode

- `bersihkan_angka(teks)` — parser angka rupiah, mengembalikan `None`
  (bukan `0.0`) bila gagal parse, agar kesalahan input tidak
  tersembunyi.
- `hitung_keputusan(prediksi, kas, target, toleransi)` — fungsi murni
  rumus ORDER/REMISE.
- `muat_prediksi(path)` — membaca `prediksi_lstm.csv`, raise
  `FileNotFoundError` bila tidak ada (ditangani oleh UI).
- `AplikasiKasUI` — seluruh lapisan Tkinter/ttkbootstrap, dipisah dari
  logika di atas dan baru mengimpor `ttkbootstrap` saat dipakai.

## Database

SQLite (`kas_management.db`, dibuat otomatis), tabel `keputusan_kas`:

```sql
CREATE TABLE keputusan_kas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tanggal TEXT,
    prediksi_pagu REAL,
    target REAL,
    kas_hari_ini REAL,
    hasil REAL,
    tindakan TEXT,
    jumlah REAL,
    dicatat_pada TEXT
);
```

Semua query menggunakan parameter (`?`) untuk mencegah SQL injection.
