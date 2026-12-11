
import streamlit as st
import pandas as pd
import joblib
import os
import re
import unicodedata

# ==========================================
# KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Chatbot Akademik UIN Raden Intan Lampung",
    page_icon="🎓",
    layout="centered"
)

# ==========================================
# MEMUAT LOGO UIN
# ==========================================

if os.path.exists("logo_uin.png"):
    st.image("logo_uin.png", width=110)

# ==========================================
# MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("model_chatbot.pkl")


# ==========================================
# MEMUAT KNOWLEDGE BASE
# ==========================================

@st.cache_data
def load_knowledge_base():
    data = pd.read_csv("knowledge_base_chatbot_uin_fst.csv")

    data.columns = data.columns.str.strip()

    data["intent"] = (
        data["intent"].astype(str).str.strip().str.upper()
    )

    data["answer"] = data["answer"].fillna("")

    return data


try:
    model = load_model()
    kb = load_knowledge_base()

except Exception as e:
    st.error("Terjadi kesalahan saat memuat aplikasi.")
    st.code(str(e))
    st.stop()


# ==========================================
# NORMALISASI PERTANYAAN
# ==========================================

def normalize_text(text):
    text = str(text).lower().strip()

    text = unicodedata.normalize("NFKC", text)

    text = re.sub(r'[^a-z0-9\s]', ' ', text)

    text = re.sub(r'\s+', ' ', text)

    return text


# ==========================================
# KAMUS KATA KUNCI
# ==========================================

keyword_intents = {

    "SALAM": [
        "halo", "hai", "assalamualaikum",
        "selamat pagi", "selamat siang",
        "selamat sore", "selamat malam",
        "apa kabar"
    ],

    "KRS": [
        "krs", "kartu rencana studi",
        "isi krs", "mengisi krs",
        "pengisian krs", "ambil mata kuliah",
        "memilih mata kuliah", "rencana studi",
        "kontrak mata kuliah"
    ],

    "KHS": [
        "khs", "kartu hasil studi",
        "hasil studi", "melihat nilai",
        "cek nilai", "nilai semester",
        "nilai kuliah", "transkrip nilai"
    ],

    "PERUBAHAN_KRS": [
        "perubahan krs", "ubah krs",
        "mengubah krs", "ganti krs",
        "mengganti krs", "revisi krs",
        "hapus mata kuliah", "tambah mata kuliah"
    ],

    "UKT": [
        "ukt", "uang kuliah tunggal",
        "pembayaran kuliah", "biaya kuliah",
        "bayar kuliah", "tagihan kuliah",
        "cicilan kuliah", "keringanan ukt",
        "penurunan ukt"
    ],

    "CUTI_KULIAH": [
        "cuti", "cuti kuliah",
        "cuti mahasiswa", "izin cuti",
        "berhenti kuliah sementara",
        "mengajukan cuti"
    ],

    "AKTIF_KEMBALI": [
        "aktif kembali", "mengaktifkan kembali",
        "kembali kuliah", "habis cuti",
        "setelah cuti", "registrasi ulang setelah cuti"
    ],

    "KALENDER_AKADEMIK": [
        "kalender akademik", "jadwal akademik",
        "jadwal kuliah", "tanggal perkuliahan",
        "awal semester", "akhir semester",
        "jadwal ujian", "jadwal semester"
    ],

    "BEASISWA": [
        "beasiswa", "informasi beasiswa",
        "pendaftaran beasiswa", "syarat beasiswa",
        "bantuan pendidikan", "beasiswa kuliah",
        "beasiswa mahasiswa"
    ],

    "PROFIL_FST": [
        "profil fst", "fakultas sains dan teknologi",
        "fakultas fst", "tentang fst",
        "jurusan fst", "program studi fst",
        "prodi fst"
    ],

    "LAYANAN_AKADEMIK_FST": [
        "layanan akademik", "pelayanan akademik",
        "administrasi akademik", "layanan fakultas",
        "pelayanan mahasiswa", "informasi akademik",
        "bagian akademik", "admin akademik"
    ],

    "SUKET_MASIH_KULIAH": [
        "surat masih kuliah", "surat aktif kuliah",
        "surat keterangan mahasiswa",
        "surat keterangan masih kuliah",
        "bukti masih kuliah"
    ],

    "FORM_CUTI_FST": [
        "form cuti", "formulir cuti",
        "formulir permohonan cuti",
        "download form cuti"
    ],

    "FORM_AKTIF_KEMBALI_FST": [
        "form aktif kembali", "formulir aktif kembali",
        "formulir sk aktif kembali"
    ],

    "SURAT_IZIN_MAGANG": [
        "surat magang", "izin magang",
        "surat izin magang", "kerja praktik",
        "kerja praktek", "surat kerja praktik"
    ],

    "SURAT_RISET": [
        "surat riset", "surat penelitian",
        "izin penelitian", "surat izin penelitian",
        "permohonan riset"
    ],

    "SURAT_PRA_RISET": [
        "pra riset", "pra penelitian",
        "surat pra riset", "surat prariset"
    ],

    "FORM_NILAI_PPI": [
        "form nilai ppi", "nilai ppi",
        "formulir nilai ppi"
    ],

    "SURAT_KETERANGAN_LULUS": [
        "surat keterangan lulus", "suket lulus",
        "bukti kelulusan", "surat lulus"
    ],

    "FORM_BEASISWA_FST": [
        "form beasiswa", "formulir beasiswa",
        "form pengajuan beasiswa"
    ],

    "SURAT_BEBAS_PERPUS_FST": [
        "bebas perpustakaan fakultas",
        "surat bebas perpus fakultas",
        "bebas perpus fst"
    ],

    "SURAT_BEBAS_PERPUS_PUSAT": [
        "bebas perpustakaan pusat",
        "surat bebas perpus pusat"
    ],

    "FORM_BEAS_UKT": [
        "form bebas ukt", "formulir bebas ukt"
    ]
}


# ==========================================
# DETEKSI INTENT BERDASARKAN KATA KUNCI
# ==========================================

def detect_keyword(question):

    text = normalize_text(question)

    available_intents = set(kb["intent"].unique())

    # Prioritas agar kategori khusus tidak tertukar
    priority = [
        "PERUBAHAN_KRS",
        "FORM_AKTIF_KEMBALI_FST",
        "FORM_CUTI_FST",
        "FORM_BEASISWA_FST",
        "SURAT_BEBAS_PERPUS_PUSAT",
        "SUR
