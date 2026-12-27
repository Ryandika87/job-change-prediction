import os

import joblib
import pandas as pd
import streamlit as st

from pembersihan import bersihkan  # wajib di-import agar model bisa dimuat

# Favicon api hijau; kalau file tidak ada, pakai emoji sebagai cadangan
_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
_ikon = os.path.join(_dir, "flame.png")
st.set_page_config(page_title="Prediksi Keinginan Pindah Kerja",
                   page_icon=_ikon if os.path.exists(_ikon) else "🔥", layout="wide")


@st.cache_resource
def muat_model():
    return joblib.load("model_pindah_kerja.joblib")


paket = muat_model()
model = paket["pipeline"]
pilihan = paket["pilihan"]
info = paket["info_numerik"]

# Label dan penjelasan setiap fitur
LABEL = {
    "jenis_kelamin": ("Jenis kelamin", "Jenis kelamin peserta"),
    "pendidikan": ("Pendidikan terakhir", "Jenjang pendidikan peserta"),
    "jurusan": ("Jurusan", "Bidang jurusan pendidikan"),
    "status_kuliah": ("Status kuliah", "Apakah peserta sedang kuliah"),
    "kode_kota": ("Kode kota", "Kode kota tempat tinggal peserta"),
    "indeks_pembangunan_kota": ("Indeks pembangunan kota", "Skala 0–1, makin tinggi makin maju"),
    "pengalaman_relevan": ("Pengalaman relevan", "Punya pengalaman kerja di bidang data?"),
    "lama_pengalaman_thn": ("Lama pengalaman kerja (tahun)", "Total pengalaman kerja"),
    "jeda_pindah_kerja_thn": ("Jeda pindah kerja (tahun)", "Selisih tahun antara pekerjaan sebelumnya dan sekarang"),
    "ukuran_perusahaan": ("Ukuran perusahaan (karyawan)", "Jumlah karyawan di perusahaan saat ini"),
    "tipe_perusahaan": ("Tipe perusahaan", "Jenis perusahaan tempat bekerja saat ini"),
    "kode_departemen_asal": ("Kode departemen asal", "Format: DEPARTEMEN-PROVINSI-NOMOR"),
    "skor_kepuasan_kerja": ("Skor kepuasan kerja", "Makin tinggi makin puas dengan pekerjaan sekarang"),
    "persentase_kenaikan_gaji": ("Kenaikan gaji terakhir (%)", "Persentase kenaikan gaji"),
    "estimasi_gaji_bulanan_juta": ("Estimasi gaji bulanan (juta Rp)", "Gaji bulanan saat ini"),
    "jarak_rumah_ke_kantor_km": ("Jarak rumah ke kantor (km)", "Jarak tempuh ke tempat kerja"),
    "sumber_info": ("Sumber informasi program", "Dari mana peserta mengetahui pelatihan"),
    "jam_pelatihan": ("Jam pelatihan", "Jumlah jam pelatihan yang diselesaikan"),
    "jumlah_modul_selesai": ("Jumlah modul selesai", "Modul pelatihan yang sudah diselesaikan"),
    "skor_tes_awal": ("Skor tes awal", "Skor tes awal pelatihan"),
    "sertifikasi_it": ("Sertifikasi IT", "Sertifikasi IT yang dimiliki"),
    "kegiatan_ekstrakurikuler": ("Kegiatan ekstrakurikuler", "Kegiatan di luar pekerjaan"),
}

KELOMPOK = {
    "👤 Data diri & pendidikan": ["jenis_kelamin", "pendidikan", "jurusan", "status_kuliah",
                                  "kode_kota", "indeks_pembangunan_kota"],
    "🏢 Pengalaman & perusahaan": ["pengalaman_relevan", "lama_pengalaman_thn", "jeda_pindah_kerja_thn",
                                   "ukuran_perusahaan", "tipe_perusahaan", "kode_departemen_asal"],
    "💰 Pekerjaan & gaji": ["skor_kepuasan_kerja", "persentase_kenaikan_gaji", "estimasi_gaji_bulanan_juta",
                           "jarak_rumah_ke_kantor_km"],
    "📚 Aktivitas pelatihan": ["sumber_info", "jam_pelatihan", "jumlah_modul_selesai", "skor_tes_awal",
                              "sertifikasi_it", "kegiatan_ekstrakurikuler"],
}


# Format tampilan kolom angka: (jumlah desimal, langkah tombol +/-)
FORMAT_ANGKA = {
    "indeks_pembangunan_kota": (3, 0.01),
    "skor_kepuasan_kerja": (1, 1.0),
    "persentase_kenaikan_gaji": (2, 0.5),
    "estimasi_gaji_bulanan_juta": (2, 0.5),
    "jarak_rumah_ke_kantor_km": (1, 1.0),
    "jam_pelatihan": (0, 1),
    "jumlah_modul_selesai": (0, 1),
    "skor_tes_awal": (1, 1.0),
}
SINGKATAN = {"stem", "sd", "smp", "sma", "smk", "s1", "s2", "s3", "d3", "lsm", "pt", "it", "hr", "ml", "etl", "ops", "fin",
             "bumn", "ngo"}


def tampil(nilai):
    """Teks pilihan dirapikan: huruf besar di awal kalimat, singkatan & kode (K114) huruf kapital semua."""
    kata = str(nilai).split(" ")
    hasil = []
    for i, k in enumerate(kata):
        inti = k.strip("()")
        if inti in SINGKATAN or (inti[:1].isalpha() and inti[1:].isdigit()):
            hasil.append(k.upper())
        elif i == 0:
            hasil.append(k[:1].upper() + k[1:])
        else:
            hasil.append(k)
    return " ".join(hasil)


def input_fitur(kolom, wadah):
    label, bantuan = LABEL[kolom]
    if kolom in pilihan:
        opsi = pilihan[kolom]
        return wadah.selectbox(label, opsi, help=bantuan, format_func=tampil)
    if kolom == "kode_departemen_asal":
        return wadah.text_input(label, value=str(paket["contoh_kode_departemen"]), help=bantuan)
    batas = info[kolom]
    desimal, langkah = FORMAT_ANGKA[kolom]
    if desimal == 0:
        return wadah.number_input(label, min_value=int(batas["min"]), max_value=int(batas["max"]),
                                  value=int(round(batas["median"])), step=1, help=bantuan)
    return wadah.number_input(label, min_value=float(batas["min"]), max_value=float(batas["max"]),
                              value=float(round(batas["median"], desimal)), step=float(langkah),
                              format=f"%.{desimal}f", help=bantuan)


# ---------------- Tema "Hujan Teal" ----------------
# Warna dasar diatur di .streamlit/config.toml; CSS ini menambah efek hujan,
# panel bersudut membulat, dan aksen teal seperti tema desktop.
st.markdown("""
<style>
:root {
  --bg: #1c2b33; --panel: #213641; --surface: #3e545f; --fg: #c8d3e0;
  --teal: #5fb3a8; --blue: #6a8fd6; --pink: #c46ac9; --green: #6fae7d;
}
/* Kunci tampilan ke tema gelap Hujan Teal, walau pengguna memilih Light mode */
.stApp, [data-testid="stAppViewContainer"] {
  background: radial-gradient(ellipse at top, #24404c 0%, var(--bg) 60%) !important;
  color: var(--fg) !important;
}
.block-container, .block-container p, .block-container li, .block-container label,
.block-container [data-testid="stMarkdownContainer"],
[data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] p,
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
  color: var(--fg) !important;
}
/* Garis hujan halus di latar */
[data-testid="stAppViewContainer"]::before {
  content: ""; position: fixed; inset: -100px 0 0 0; pointer-events: none; z-index: 0;
  background-image:
    repeating-linear-gradient(100deg, transparent 0 46px, rgba(200,211,224,.05) 46px 47px, transparent 47px 93px),
    repeating-linear-gradient(100deg, transparent 0 71px, rgba(95,179,168,.06) 71px 72px, transparent 72px 140px);
  background-size: 100% 220px;
  animation: hujan 1.4s linear infinite;
}
@keyframes hujan { from { background-position: 0 0; } to { background-position: -38px 220px; } }
[data-testid="stHeader"] { background: transparent; }
.block-container { position: relative; z-index: 1; }

h1 { color: var(--fg) !important; border-bottom: 2px solid var(--teal); padding-bottom: .4rem; }
h2, h3, h4 { color: var(--teal) !important; }

/* Panel: formulir, kotak metrik, expander */
[data-testid="stForm"], [data-testid="stMetric"], [data-testid="stExpander"] details {
  background: rgba(33,54,65,.85); border: 1px solid var(--surface);
  border-radius: 14px; backdrop-filter: blur(4px);
}
[data-testid="stForm"] { padding: 1.2rem 1.5rem; }
[data-testid="stMetric"] { padding: .8rem 1rem; }
[data-testid="stMetricValue"] { color: var(--teal); }

/* Navbar: strip tab dibuat jadi bar navigasi yang menempel di atas */
.stTabs [data-baseweb="tab-list"] {
  gap: .3rem;
  background: var(--panel);
  padding: .4rem .5rem;
  border-radius: 12px;
  border: 1px solid var(--surface);
  position: sticky; top: .5rem; z-index: 50;
  box-shadow: 0 4px 14px rgba(0,0,0,.25);
}
.stTabs [data-baseweb="tab-list"] button[data-baseweb="tab"] {
  background: transparent; border-radius: 9px; padding: .45rem 1.2rem;
  color: var(--fg); transition: background .15s, color .15s;
}
.stTabs [data-baseweb="tab-list"] button[data-baseweb="tab"] p { font-weight: 600; }
.stTabs [data-baseweb="tab-list"] button[data-baseweb="tab"]:hover {
  background: rgba(95,179,168,.12); color: var(--teal);
}
.stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {
  background: var(--teal); color: var(--bg) !important;
}
.stTabs [data-baseweb="tab-list"] button[aria-selected="true"] p { color: var(--bg) !important; }
/* sembunyikan garis bawah bawaan tab */
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* Isian */
[data-baseweb="select"] > div, [data-baseweb="input"], [data-testid="stNumberInput"] input {
  background: var(--bg) !important; border-color: var(--surface) !important; border-radius: 8px;
}
/* Teks di dalam isian dipaksa terang (kalau tidak, gelap di atas gelap saat Light mode) */
[data-testid="stNumberInput"] input, [data-baseweb="input"] input,
[data-baseweb="select"] div, [data-baseweb="select"] span,
[data-testid="stNumberInput"] input::placeholder {
  color: var(--fg) !important; -webkit-text-fill-color: var(--fg) !important;
}
/* Tombol +/- stepper angka */
[data-testid="stNumberInput"] button { background: var(--panel) !important; color: var(--fg) !important; }
/* Daftar pilihan dropdown saat dibuka */
[data-baseweb="popover"] [role="option"], [data-baseweb="menu"] li {
  background: var(--panel) !important; color: var(--fg) !important;
}
[data-baseweb="popover"] [role="option"]:hover, [data-baseweb="menu"] li:hover {
  background: var(--surface) !important;
}

/* Tombol */
[data-testid="stFormSubmitButton"] button {
  background: var(--teal); color: var(--bg); border: none; border-radius: 10px;
  font-weight: 600; padding: .5rem 2rem;
}
[data-testid="stFormSubmitButton"] button:hover { background: #7fd0c4; color: var(--bg); }

/* Kotak hasil: merah muda (pindah) dan hijau (bertahan) dari palet */
[data-testid="stAlert"] { border-radius: 12px; }
[data-testid="stProgress"] > div > div > div > div { background: var(--teal); }
</style>
""", unsafe_allow_html=True)


# ---------------- Tampilan ----------------
st.title("💼 Prediksi Keinginan Pindah Kerja Peserta Pelatihan")
st.write("Aplikasi ini memprediksi apakah seorang peserta pelatihan **ingin pindah kerja** berdasarkan data diri, "
         "pengalaman, kondisi perusahaan, dan aktivitas pelatihannya. "
         f"Model yang dipakai: **{paket['nama_model']}** (hasil hyperparameter tuning).")

tab_prediksi, tab_faktor, tab_model = st.tabs(["🔮 Prediksi", "📊 Faktor terpenting", "ℹ️ Tentang model"])

with tab_prediksi:
    with st.form("form_prediksi"):
        data = {}
        for judul, daftar in KELOMPOK.items():
            st.subheader(judul)
            n_kolom = 2 if len(daftar) % 3 else 3
            kolom_ui = st.columns(n_kolom)
            for i, kolom in enumerate(daftar):
                data[kolom] = input_fitur(kolom, kolom_ui[i % n_kolom])
        kirim = st.form_submit_button("Prediksi", type="primary")

    if kirim:
        masukan = pd.DataFrame([data])
        peluang = float(model.predict_proba(masukan)[0, 1])
        prediksi = int(model.predict(masukan)[0])

        st.divider()
        kiri, kanan = st.columns([1, 2])
        kiri.metric("Peluang ingin pindah kerja", f"{peluang:.1%}")
        kiri.progress(peluang)
        if prediksi == 1:
            kanan.error("### ⚠️ Peserta diprediksi INGIN PINDAH KERJA\n"
                        "Pertimbangkan pendekatan retensi, misalnya diskusi kepuasan kerja atau rencana karier.")
        else:
            kanan.success("### ✅ Peserta diprediksi TIDAK ingin pindah kerja\n"
                          "Peserta cenderung bertahan di pekerjaannya saat ini.")
        with st.expander("Lihat data yang dikirim ke model"):
            st.dataframe(pd.DataFrame({"Fitur": [LABEL[k][0] for k in data],
                                       "Nilai": [tampil(v) if isinstance(v, str) else f"{v:g}" for v in data.values()]}),
                         hide_index=True)

with tab_faktor:
    st.subheader("Faktor yang paling memengaruhi prediksi")
    st.write("Dihitung dengan *permutation importance*: seberapa besar F1-score turun jika isi satu fitur diacak. "
             "Semakin panjang batangnya, semakin penting fitur tersebut bagi model.")
    importance = paket["importance"].sort_values(ascending=False).head(10)
    importance.index = [LABEL.get(k, (k,))[0] for k in importance.index]
    st.bar_chart(importance, horizontal=True, color="#5fb3a8")
    st.info("Peserta dengan kepuasan kerja rendah, kenaikan gaji kecil, dan berasal dari kota dengan indeks "
            "pembangunan lebih rendah cenderung lebih ingin pindah kerja.")

with tab_model:
    st.subheader("Kenapa Logistic Regression?")
    st.write("Dari tiga model hasil tuning (Logistic Regression, Random Forest, dan Voting), F1-score ketiganya "
             "berdekatan. Logistic Regression dipilih karena **paling stabil** (F1 data latih dan data uji hampir "
             "sama, tidak overfitting) dan **paling sederhana**: hanya dua parameter yang dituning, jauh lebih "
             "sedikit dibanding Random Forest.")
    st.subheader("Performa model pada data uji")
    m = paket["metrik"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Accuracy", f"{m['accuracy']:.3f}")
    k2.metric("Precision", f"{m['precision']:.3f}")
    k3.metric("Recall", f"{m['recall']:.3f}")
    k4.metric("F1-score", f"{m['f1']:.3f}")
    st.write("**Parameter terbaik hasil tuning:**")
    st.json({k.replace("model__", ""): str(v) for k, v in paket["parameter"].items()})
    st.write("**Penjelasan fitur:**")
    st.dataframe(pd.DataFrame([{"Fitur": v[0], "Keterangan": v[1]} for v in LABEL.values()]), hide_index=True)
    st.caption("Fitur `sudah_ajukan_resign` dan `akses_lamaran_linkedin` tidak dipakai karena berisiko data leakage.")
