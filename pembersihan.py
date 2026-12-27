import re
import numpy as np
import pandas as pd

KOLOM_DIBUANG = ['id_peserta', 'tanggal_daftar', 'sudah_ajukan_resign', 'akses_lamaran_linkedin', 'ingin_pindah_kerja']
NUM_COLS = ['indeks_pembangunan_kota', 'jam_pelatihan', 'skor_tes_awal', 'jumlah_modul_selesai',
            'skor_kepuasan_kerja', 'persentase_kenaikan_gaji', 'jarak_rumah_ke_kantor_km',
            'estimasi_gaji_bulanan_juta']
KOLOM_RENTANG = ['lama_pengalaman_thn', 'jeda_pindah_kerja_thn', 'ukuran_perusahaan']
PLACEHOLDER = ['?', '-', '--', '', 'unknown', 'na', 'n/a', 'null', 'none', 'tidak diisi']
SENTINEL = [9999, -999, 99999, -9999]
URUTAN_PENDIDIKAN = {
    'sd': 0, 'primary school': 0, 'smp': 1, 'sma': 2, 'smk': 2, 'high school': 2, 'diploma': 3, 'd3': 3,
    's1': 4, 'sarjana': 4, 'graduate': 4, 's2': 5, 'magister': 5, 'masters': 5, 's3': 6, 'doktor': 6, 'phd': 6,
}
ATURAN = {
    'indeks_pembangunan_kota': (0, 1),
    'jam_pelatihan': (0, None),
    'skor_tes_awal': (0, 100),
    'jumlah_modul_selesai': (0, None),
    'skor_kepuasan_kerja': (0, None),
    'persentase_kenaikan_gaji': (0, 100),
    'jarak_rumah_ke_kantor_km': (0, 200),
    'estimasi_gaji_bulanan_juta': (0.01, None),
}


def ubah_angka(x):
    """'<1' -> 0, '>20' -> 21, '4 tahun' -> 4, 'belum pernah' -> 0, '50-99' -> 74.5, 'oct-49' -> 29.5"""
    if pd.isna(x):
        return np.nan
    x = str(x).strip().lower().replace(' tahun', '').replace('oct', '10')
    try:
        if x in ['tidak pernah', 'belum pernah', 'never']:
            return 0
        if x.startswith('<'):
            return max(float(x[1:]) - 1, 0)
        if x.startswith('>'):
            return float(x[1:]) + 1
        if x.endswith('+'):
            return float(x[:-1])
        rentang = re.split(r'[-/]', x)
        if len(rentang) == 2:
            return (float(rentang[0]) + float(rentang[1])) / 2
        return float(x)
    except ValueError:
        return np.nan


def bersihkan(X):
    """Langkah pembersihan Penugasan 3 yang tidak mempelajari statistik data (aman dipakai untuk data baru)."""
    X = X.copy()
    X = X.drop(columns=[c for c in KOLOM_DIBUANG if c in X.columns])

    for col in X.select_dtypes(exclude='number').columns:
        X[col] = X[col].str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)
    X = X.replace(PLACEHOLDER, np.nan)

    for col in NUM_COLS:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = pd.to_numeric(X[col].astype(str).str.replace(',', '.'), errors='coerce')
    X[NUM_COLS] = X[NUM_COLS].replace(SENTINEL, np.nan)

    for col in KOLOM_RENTANG:
        X[col] = X[col].apply(ubah_angka).astype(float)
    X['ukuran_perusahaan'] = np.log10(X['ukuran_perusahaan'].where(X['ukuran_perusahaan'] > 0))
    X['pendidikan'] = X['pendidikan'].map(URUTAN_PENDIDIKAN).astype(float)

    for col, (bawah, atas) in ATURAN.items():
        salah = X[col] < bawah
        if atas is not None:
            salah = salah | (X[col] > atas)
        X.loc[salah, col] = np.nan
    return X
