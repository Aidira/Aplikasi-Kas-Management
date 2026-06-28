"""
Aplikasi Prediksi Pagu Kas Harian Outlet (Pendukung Skripsi)

Skripsi terkait: "Analisis Algoritma LSTM untuk Prediksi Pagu Kas Harian
Outlet (Studi Kasus: BNI Cabang Tebet)" - Aditya Rafi Pratama, 221011401455,
Teknik Informatika UNPAM.

PENTING - POSISI APLIKASI INI:
Aplikasi ini HANYA alat bantu pengambilan keputusan ORDER/REMISE kas
cabang. Aplikasi TIDAK melatih atau menjalankan model LSTM. Training
dan inferensi LSTM dilakukan terpisah di Google Colab (karena laptop
pengembang terbatas pada 8GB RAM dan TensorFlow/Keras tidak muat
dijalankan bersama GUI). Hasil prediksi LSTM diekspor ke file
'prediksi_lstm.csv' dan aplikasi ini hanya MEMBACA file tersebut.

Tidak ada angka prediksi yang dikarang/di-hardcode di dalam aplikasi -
semua nilai prediksi berasal dari prediksi_lstm.csv.

Jalankan aplikasi:
    python AplikasiPrediksiPaguBNI.py

Jalankan self-test (tanpa membuka GUI, tidak butuh ttkbootstrap):
    python AplikasiPrediksiPaguBNI.py --test
"""

import csv
import os
import sqlite3
import sys
from datetime import datetime

# ---------------------------------------------------------------------------
# Konstanta default sesuai operasional cabang (jangan diubah tanpa konfirmasi)
# ---------------------------------------------------------------------------
TARGET_DEFAULT = 12_300_000_000.0
TOLERANSI_DEFAULT = 1_000_000_000.0
NAMA_DB = "kas_management.db"
NAMA_CSV_DEFAULT = "prediksi_lstm.csv"

# Metrik akurasi model, disampaikan apa adanya (tidak dipoles) - hasil
# evaluasi terpisah di Colab terhadap data historis (353 hari + outlier).
METRIK_AKURASI = {
    "mape_lstm": 12.47,
    "mape_ma3": 16.41,
    "r2_lstm": -0.02,
    "catatan": (
        "R2 LSTM bernilai negatif, menandakan model belum lebih baik dari "
        "rata-rata sederhana pada data ini. Akurasi terbatas karena jumlah "
        "data historis relatif kecil (353 hari) dan adanya outlier pada "
        "pagu kas harian. Hasil ini ditampilkan apa adanya, bukan diklaim "
        "sebagai 'sistem cerdas' yang akurat."
    ),
}


# ---------------------------------------------------------------------------
# LAPISAN LOGIKA (murni, tidak menyentuh UI/GUI sama sekali)
# ---------------------------------------------------------------------------

def bersihkan_angka(teks):
    """Ubah teks input pengguna menjadi float rupiah.

    Mengembalikan None bila gagal parse - JANGAN mengembalikan 0.0 saat
    gagal, karena pada konteks keuangan, 0.0 bisa disalahartikan sebagai
    nilai sah (misal "kas hari ini = 0") dan menyembunyikan kesalahan input.
    Pemanggil (UI) wajib menangani None sebagai input tidak valid.
    """
    if teks is None:
        return None
    teks = str(teks).strip()
    if teks == "":
        return None
    # izinkan pemisah ribuan titik/koma dan spasi, mis. "12.300.000.000"
    teks_bersih = teks.replace(" ", "").replace(".", "").replace(",", "")
    try:
        return float(teks_bersih)
    except ValueError:
        return None


def hitung_keputusan(prediksi, kas, target, toleransi=TOLERANSI_DEFAULT):
    """Hitung keputusan ORDER/REMISE/TIDAK ADA berdasarkan rumus baku.

    Rumus (FIX, tidak boleh diubah):
        hasil = prediksi_pagu_buka_besok + (target - kas_hari_ini)
        hasil > toleransi   -> ORDER  sebesar hasil
        hasil < -toleransi  -> REMISE sebesar |hasil|
        |hasil| <= toleransi -> TIDAK ADA tindakan

    Mengembalikan dict berisi seluruh komponen rincian agar UI dapat
    menampilkan transparansi perhitungan kepada pengguna.
    """
    for nama, nilai in (("prediksi", prediksi), ("kas", kas), ("target", target)):
        if nilai is None:
            raise ValueError(f"Nilai '{nama}' tidak valid (None).")

    selisih_target_kas = target - kas
    hasil = prediksi + selisih_target_kas

    if hasil > toleransi:
        tindakan = "ORDER"
        jumlah = hasil
    elif hasil < -toleransi:
        tindakan = "REMISE"
        jumlah = abs(hasil)
    else:
        tindakan = "TIDAK ADA"
        jumlah = 0.0

    return {
        "prediksi": prediksi,
        "target": target,
        "kas": kas,
        "toleransi": toleransi,
        "selisih_target_kas": selisih_target_kas,
        "hasil": hasil,
        "tindakan": tindakan,
        "jumlah": jumlah,
    }


def muat_prediksi(path=NAMA_CSV_DEFAULT):
    """Baca prediksi_lstm.csv dan kembalikan list[dict].

    Setiap dict berisi: tanggal (str), pagu_aktual (float|None),
    prediksi_lstm (float|None), diurutkan sesuai urutan file.

    Raise FileNotFoundError bila file tidak ditemukan - UI yang
    bertanggung jawab menampilkan pesan ke pengguna dan tidak crash.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File prediksi tidak ditemukan: {path}")

    baris = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        kolom_wajib = {"tanggal", "pagu_aktual", "prediksi_lstm"}
        if reader.fieldnames is None or not kolom_wajib.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"Format CSV tidak sesuai. Kolom wajib: {sorted(kolom_wajib)}"
            )
        for row in reader:
            baris.append({
                "tanggal": row["tanggal"].strip(),
                "pagu_aktual": bersihkan_angka(row["pagu_aktual"]),
                "prediksi_lstm": bersihkan_angka(row["prediksi_lstm"]),
            })
    return baris


def hitung_error_persen(aktual, prediksi):
    """Hitung error persentase |aktual-prediksi|/aktual * 100.

    Mengembalikan None bila aktual/prediksi None atau aktual == 0
    (menghindari pembagian dengan nol).
    """
    if aktual is None or prediksi is None or aktual == 0:
        return None
    return abs(aktual - prediksi) / aktual * 100.0


# ---------------------------------------------------------------------------
# LAPISAN DATABASE (SQLite, parameterized query - aman dari injection)
# ---------------------------------------------------------------------------

def siapkan_database(path_db=NAMA_DB):
    """Buat tabel keputusan_kas bila belum ada. Mengembalikan koneksi."""
    konn = sqlite3.connect(path_db)
    konn.execute(
        """
        CREATE TABLE IF NOT EXISTS keputusan_kas (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tanggal TEXT,
            prediksi_pagu REAL,
            target REAL,
            kas_hari_ini REAL,
            hasil REAL,
            tindakan TEXT,
            jumlah REAL,
            dicatat_pada TEXT
        )
        """
    )
    konn.commit()
    return konn


def simpan_keputusan(konn, tanggal, keputusan):
    """Simpan satu baris keputusan ke tabel keputusan_kas."""
    konn.execute(
        """
        INSERT INTO keputusan_kas
            (tanggal, prediksi_pagu, target, kas_hari_ini, hasil, tindakan, jumlah, dicatat_pada)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            tanggal,
            keputusan["prediksi"],
            keputusan["target"],
            keputusan["kas"],
            keputusan["hasil"],
            keputusan["tindakan"],
            keputusan["jumlah"],
            datetime.now().isoformat(timespec="seconds"),
        ),
    )
    konn.commit()


def ambil_riwayat(konn):
    """Ambil semua baris riwayat keputusan, terbaru lebih dulu."""
    kursor = konn.execute(
        "SELECT id, tanggal, prediksi_pagu, target, kas_hari_ini, hasil, tindakan, jumlah, dicatat_pada "
        "FROM keputusan_kas ORDER BY id DESC"
    )
    return kursor.fetchall()


# ---------------------------------------------------------------------------
# LAPISAN UI (ttkbootstrap) - import GUI ditunda ke dalam fungsi/kelas agar
# self-test (--test) bisa berjalan tanpa ttkbootstrap terpasang.
# ---------------------------------------------------------------------------

def format_rupiah(nilai):
    if nilai is None:
        return "-"
    return "Rp {:,.0f}".format(nilai).replace(",", ".")


class AplikasiKasUI:
    """Kelas UI utama. ttkbootstrap baru diimpor saat kelas ini dipakai."""

    def __init__(self):
        import ttkbootstrap as tb
        from ttkbootstrap.constants import BOTH, X, W, LEFT, RIGHT
        self.tb = tb
        self.BOTH, self.X, self.W, self.LEFT, self.RIGHT = BOTH, X, W, LEFT, RIGHT

        self.root = tb.Window(themename="flatly")
        self.root.title("Aplikasi Prediksi Pagu Kas Harian - BNI Cabang Tebet")
        self.root.geometry("900x600")

        self.konn = siapkan_database()
        self.data_prediksi = []
        self.error_csv = None
        try:
            self.data_prediksi = muat_prediksi()
        except (FileNotFoundError, ValueError) as exc:
            self.error_csv = str(exc)

        self._bangun_notebook()

    # -- bangun UI ----------------------------------------------------
    def _bangun_notebook(self):
        tb = self.tb
        notebook = tb.Notebook(self.root)
        notebook.pack(fill=self.BOTH, expand=True, padx=10, pady=10)

        self.tab_penyesuaian = tb.Frame(notebook)
        self.tab_prediksi = tb.Frame(notebook)
        self.tab_riwayat = tb.Frame(notebook)

        notebook.add(self.tab_penyesuaian, text="Penyesuaian Kas")
        notebook.add(self.tab_prediksi, text="Prediksi & Akurasi")
        notebook.add(self.tab_riwayat, text="Riwayat Keputusan")

        self._bangun_tab_penyesuaian()
        self._bangun_tab_prediksi()
        self._bangun_tab_riwayat()

    def _bangun_tab_penyesuaian(self):
        tb = self.tb
        frame = self.tab_penyesuaian

        if self.error_csv:
            tb.Label(
                frame,
                text=f"Peringatan: {self.error_csv}\nTombol hitung dinonaktifkan.",
                foreground="orange",
            ).pack(anchor=self.W, pady=5)

        baris_tanggal = tb.Frame(frame)
        baris_tanggal.pack(fill=self.X, pady=5)
        tb.Label(baris_tanggal, text="Tanggal prediksi:", width=20).pack(side=self.LEFT)
        tanggal_list = [b["tanggal"] for b in self.data_prediksi]
        self.var_tanggal = self.tb.StringVar()
        combo = tb.Combobox(baris_tanggal, textvariable=self.var_tanggal, values=tanggal_list, state="readonly")
        combo.pack(side=self.LEFT, padx=5)
        if tanggal_list:
            combo.current(0)
        combo.bind("<<ComboboxSelected>>", lambda e: self._update_prediksi_label())

        baris_prediksi = tb.Frame(frame)
        baris_prediksi.pack(fill=self.X, pady=5)
        tb.Label(baris_prediksi, text="Prediksi pagu buka besok:", width=20).pack(side=self.LEFT)
        self.label_prediksi = tb.Label(baris_prediksi, text="-", font=("Segoe UI", 11, "bold"))
        self.label_prediksi.pack(side=self.LEFT, padx=5)

        baris_kas = tb.Frame(frame)
        baris_kas.pack(fill=self.X, pady=5)
        tb.Label(baris_kas, text="Kas hari ini (Rp):", width=20).pack(side=self.LEFT)
        self.entry_kas = tb.Entry(baris_kas, width=25)
        self.entry_kas.pack(side=self.LEFT, padx=5)

        baris_target = tb.Frame(frame)
        baris_target.pack(fill=self.X, pady=5)
        tb.Label(baris_target, text="Target (Rp):", width=20).pack(side=self.LEFT)
        self.entry_target = tb.Entry(baris_target, width=25)
        self.entry_target.insert(0, str(int(TARGET_DEFAULT)))
        self.entry_target.pack(side=self.LEFT, padx=5)

        baris_toleransi = tb.Frame(frame)
        baris_toleransi.pack(fill=self.X, pady=5)
        tb.Label(baris_toleransi, text="Toleransi (Rp):", width=20).pack(side=self.LEFT)
        self.entry_toleransi = tb.Entry(baris_toleransi, width=25)
        self.entry_toleransi.insert(0, str(int(TOLERANSI_DEFAULT)))
        self.entry_toleransi.pack(side=self.LEFT, padx=5)

        baris_tombol = tb.Frame(frame)
        baris_tombol.pack(fill=self.X, pady=10)
        btn_hitung = tb.Button(baris_tombol, text="Hitung", command=self._on_hitung)
        btn_hitung.pack(side=self.LEFT, padx=5)
        self.btn_simpan = tb.Button(
            baris_tombol, text="Simpan ke Database", command=self._on_simpan, state="disabled"
        )
        self.btn_simpan.pack(side=self.LEFT, padx=5)
        if self.error_csv:
            btn_hitung.configure(state="disabled")

        self.label_hasil = tb.Label(frame, text="", font=("Segoe UI", 12, "bold"))
        self.label_hasil.pack(anchor=self.W, pady=5)
        self.label_rincian = tb.Label(frame, text="", justify="left")
        self.label_rincian.pack(anchor=self.W, pady=5)

        self._update_prediksi_label()
        self._keputusan_terkini = None

    def _cari_baris(self, tanggal):
        for b in self.data_prediksi:
            if b["tanggal"] == tanggal:
                return b
        return None

    def _update_prediksi_label(self):
        baris = self._cari_baris(self.var_tanggal.get())
        if baris is None:
            self.label_prediksi.configure(text="-")
            return
        self.label_prediksi.configure(text=format_rupiah(baris["prediksi_lstm"]))

    def _on_hitung(self):
        baris = self._cari_baris(self.var_tanggal.get())
        if baris is None or baris["prediksi_lstm"] is None:
            self.label_hasil.configure(text="Prediksi tidak tersedia untuk tanggal ini.", foreground="red")
            return

        kas = bersihkan_angka(self.entry_kas.get())
        target = bersihkan_angka(self.entry_target.get())
        toleransi = bersihkan_angka(self.entry_toleransi.get())

        if kas is None or target is None or toleransi is None:
            self.label_hasil.configure(
                text="Input tidak valid. Pastikan kas, target, dan toleransi berupa angka.",
                foreground="red",
            )
            self.btn_simpan.configure(state="disabled")
            return

        keputusan = hitung_keputusan(baris["prediksi_lstm"], kas, target, toleransi)
        self._keputusan_terkini = (self.var_tanggal.get(), keputusan)

        warna = {"ORDER": "blue", "REMISE": "orange", "TIDAK ADA": "green"}[keputusan["tindakan"]]
        teks_hasil = f"{keputusan['tindakan']}"
        if keputusan["tindakan"] != "TIDAK ADA":
            teks_hasil += f" sebesar {format_rupiah(keputusan['jumlah'])}"
        self.label_hasil.configure(text=teks_hasil, foreground=warna)

        rincian = (
            f"Prediksi pagu buka : {format_rupiah(keputusan['prediksi'])}\n"
            f"Target             : {format_rupiah(keputusan['target'])}\n"
            f"Kas hari ini       : {format_rupiah(keputusan['kas'])}\n"
            f"(Target - Kas)     : {format_rupiah(keputusan['selisih_target_kas'])}\n"
            f"Hasil              : {format_rupiah(keputusan['hasil'])}"
        )
        self.label_rincian.configure(text=rincian)
        self.btn_simpan.configure(state="normal")

    def _on_simpan(self):
        if self._keputusan_terkini is None:
            return
        tanggal, keputusan = self._keputusan_terkini
        simpan_keputusan(self.konn, tanggal, keputusan)
        self.label_hasil.configure(text=self.label_hasil.cget("text") + "  (tersimpan)")
        self._refresh_riwayat()

    def _bangun_tab_prediksi(self):
        tb = self.tb
        frame = self.tab_prediksi

        teks_metrik = (
            f"MAPE LSTM : {METRIK_AKURASI['mape_lstm']:.2f}%\n"
            f"MAPE MA3  : {METRIK_AKURASI['mape_ma3']:.2f}%\n"
            f"R2 LSTM   : {METRIK_AKURASI['r2_lstm']:.2f}\n\n"
            f"Catatan: {METRIK_AKURASI['catatan']}"
        )
        tb.Label(frame, text=teks_metrik, justify="left", wraplength=820).pack(anchor=self.W, padx=5, pady=10)

        kolom = ("tanggal", "aktual", "prediksi", "selisih", "error_persen")
        tree = tb.Treeview(frame, columns=kolom, show="headings", height=12)
        judul = {
            "tanggal": "Tanggal",
            "aktual": "Pagu Aktual",
            "prediksi": "Prediksi LSTM",
            "selisih": "Selisih",
            "error_persen": "Error %",
        }
        for k in kolom:
            tree.heading(k, text=judul[k])
            tree.column(k, width=150, anchor="center")
        tree.pack(fill=self.BOTH, expand=True, padx=5, pady=5)

        for b in self.data_prediksi:
            aktual, prediksi = b["pagu_aktual"], b["prediksi_lstm"]
            selisih = None if aktual is None or prediksi is None else aktual - prediksi
            err = hitung_error_persen(aktual, prediksi)
            tree.insert("", "end", values=(
                b["tanggal"],
                format_rupiah(aktual),
                format_rupiah(prediksi),
                format_rupiah(selisih),
                "-" if err is None else f"{err:.2f}%",
            ))

    def _bangun_tab_riwayat(self):
        tb = self.tb
        frame = self.tab_riwayat

        baris_tombol = tb.Frame(frame)
        baris_tombol.pack(fill=self.X, pady=5)
        tb.Button(baris_tombol, text="Muat Ulang", command=self._refresh_riwayat).pack(side=self.LEFT, padx=5)
        tb.Button(baris_tombol, text="Ekspor CSV", command=self._ekspor_csv).pack(side=self.LEFT, padx=5)

        kolom = ("tanggal", "prediksi", "target", "kas", "tindakan", "jumlah", "dicatat_pada")
        self.tree_riwayat = tb.Treeview(frame, columns=kolom, show="headings", height=15)
        judul = {
            "tanggal": "Tanggal",
            "prediksi": "Prediksi",
            "target": "Target",
            "kas": "Kas Hari Ini",
            "tindakan": "Tindakan",
            "jumlah": "Jumlah",
            "dicatat_pada": "Dicatat Pada",
        }
        for k in kolom:
            self.tree_riwayat.heading(k, text=judul[k])
            self.tree_riwayat.column(k, width=130, anchor="center")
        self.tree_riwayat.pack(fill=self.BOTH, expand=True, padx=5, pady=5)

        self._refresh_riwayat()

    def _refresh_riwayat(self):
        for item in self.tree_riwayat.get_children():
            self.tree_riwayat.delete(item)
        for row in ambil_riwayat(self.konn):
            (_id, tanggal, prediksi, target, kas, _hasil, tindakan, jumlah, dicatat_pada) = row
            self.tree_riwayat.insert("", "end", values=(
                tanggal,
                format_rupiah(prediksi),
                format_rupiah(target),
                format_rupiah(kas),
                tindakan,
                format_rupiah(jumlah),
                dicatat_pada,
            ))

    def _ekspor_csv(self):
        import tkinter.filedialog as filedialog
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile="riwayat_keputusan_kas.csv",
            filetypes=[("CSV", "*.csv")],
        )
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["id", "tanggal", "prediksi_pagu", "target", "kas_hari_ini", "hasil", "tindakan", "jumlah", "dicatat_pada"]
            )
            writer.writerows(ambil_riwayat(self.konn))

    def jalankan(self):
        self.root.mainloop()


# ---------------------------------------------------------------------------
# SELF-TEST (tanpa GUI) - jalankan: python AplikasiPrediksiPaguBNI.py --test
# ---------------------------------------------------------------------------

def jalankan_self_test():
    # 1. bersihkan_angka
    assert bersihkan_angka("12.300.000.000") == 12_300_000_000.0
    assert bersihkan_angka("9300000000") == 9_300_000_000.0
    assert bersihkan_angka("") is None
    assert bersihkan_angka(None) is None
    assert bersihkan_angka("abc") is None

    # 2. hitung_keputusan - contoh uji dari spesifikasi -> ORDER 15.5M
    hasil = hitung_keputusan(
        prediksi=12_500_000_000,
        kas=9_300_000_000,
        target=12_300_000_000,
    )
    assert hasil["hasil"] == 15_500_000_000
    assert hasil["tindakan"] == "ORDER"
    assert hasil["jumlah"] == 15_500_000_000

    # 3. kasus REMISE
    hasil_remise = hitung_keputusan(prediksi=1_000_000_000, kas=15_000_000_000, target=12_300_000_000)
    assert hasil_remise["tindakan"] == "REMISE"
    assert hasil_remise["jumlah"] == abs(hasil_remise["hasil"])

    # 4. kasus TIDAK ADA (dalam toleransi)
    hasil_netral = hitung_keputusan(prediksi=500_000_000, kas=12_300_000_000, target=12_300_000_000)
    assert hasil_netral["tindakan"] == "TIDAK ADA"
    assert hasil_netral["jumlah"] == 0.0

    # 5. muat_prediksi - file tidak ada
    try:
        muat_prediksi("file_tidak_ada.csv")
        raise AssertionError("Seharusnya raise FileNotFoundError")
    except FileNotFoundError:
        pass

    # 6. muat_prediksi - verifikasi nilai acuan 2025-01-02
    if os.path.isfile(NAMA_CSV_DEFAULT):
        data = muat_prediksi(NAMA_CSV_DEFAULT)
        baris_0102 = next((b for b in data if b["tanggal"] == "2025-01-02"), None)
        assert baris_0102 is not None, "Baris 2025-01-02 tidak ditemukan di CSV"
        assert baris_0102["pagu_aktual"] == 7_092_635_640.0, (
            f"Nilai acuan 2025-01-02 salah: {baris_0102['pagu_aktual']}"
        )

    # 7. hitung_error_persen
    assert abs(hitung_error_persen(100, 110) - 10.0) < 1e-9
    assert hitung_error_persen(0, 110) is None
    assert hitung_error_persen(None, 110) is None

    print("Semua self-test lolos.")


def main():
    if "--test" in sys.argv:
        jalankan_self_test()
        return
    app = AplikasiKasUI()
    app.jalankan()


if __name__ == "__main__":
    main()
