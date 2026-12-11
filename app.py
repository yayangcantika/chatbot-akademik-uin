
import streamlit as st
import pandas as pd
import joblib
import os
import re
import unicodedata

# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Chatbot Akademik UIN Raden Intan Lampung",
    page_icon="🎓",
    layout="centered"
)

# ==========================================
# 2. MEMUAT LOGO UIN
# ==========================================

if os.path.exists("logo_uin.png"):
    st.image("logo_uin.png", width=110)

# ==========================================
# 3. MEMUAT MODEL CHATBOT
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("model_chatbot.pkl")


# ==========================================
# 4. MEMUAT KNOWLEDGE BASE
# ==========================================

@st.cache_data
def load_knowledge_base():

    data = pd.read_csv(
        "knowledge_base_chatbot_uin_fst.csv",
        encoding="utf-8-sig"
    )

    data.columns = data.columns.str.strip()

    data["intent"] = (
        data["intent"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    data["answer"] = data["answer"].fillna("")

    return data


# ==========================================
# 5. INISIALISASI MODEL DAN DATA
# ==========================================

try:
    model = load_model()
    kb = load_knowledge_base()

except Exception as e:
    st.error("Terjadi kesalahan saat memuat aplikasi.")
    st.code(str(e))
    st.stop()


# ==========================================
# 6. NORMALISASI PERTANYAAN
# ==========================================

def normalize_text(text):

    text = str(text).lower().strip()

    text = unicodedata.normalize("NFKC", text)

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text


# ==========================================
# 7. KAMUS KATA KUNCI
# ==========================================

keyword_intents = {

    "SALAM": [
        "halo", "hai", "assalamualaikum",
        "selamat pagi", "selamat siang",
        "selamat sore", "selamat malam",
        "apa kabar"
    ],

    "PERUBAHAN_KRS": [
        "perubahan krs", "ubah krs",
        "mengubah krs", "ganti krs",
        "mengganti krs", "revisi krs",
        "hapus mata kuliah", "tambah mata kuliah"
    ],

    "FORM_AKTIF_KEMBALI_FST": [
        "form aktif kembali",
        "formulir aktif kembali",
        "form sk aktif kembali"
    ],

    "FORM_CUTI_FST": [
        "form cuti", "formulir cuti",
        "formulir permohonan cuti",
        "download form cuti"
    ],

    "FORM_BEASISWA_FST": [
        "form beasiswa",
        "formulir beasiswa",
        "form pengajuan beasiswa"
    ],

    "SURAT_BEBAS_PERPUS_PUSAT": [
        "bebas perpustakaan pusat",
        "surat bebas perpus pusat"
    ],

    "SURAT_BEBAS_PERPUS_FST": [
        "bebas perpustakaan fakultas",
        "surat bebas perpus fakultas",
        "bebas perpus fst"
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
        "surat keterangan lulus",
        "suket lulus", "bukti kelulusan",
        "surat lulus"
    ],

    "SUKET_MASIH_KULIAH": [
        "surat masih kuliah",
        "surat aktif kuliah",
        "surat keterangan mahasiswa",
        "surat keterangan masih kuliah",
        "bukti masih kuliah"
    ],

    "FORM_BEBAS_UKT": [
        "form bebas ukt",
        "formulir bebas ukt"
    ],

    "SURAT_BERKELAKUAN_BAIK": [
        "surat berkelakuan baik",
        "surat keterangan berkelakuan baik"
    ],

    "SURAT_SUM BANGAN_BUKU": [
        "surat sumbangan buku",
        "sumbangan buku",
        "bebas sumbangan buku"
    ],

    "AKTIF_KEMBALI": [
        "aktif kembali", "mengaktifkan kembali",
        "kembali kuliah", "habis cuti",
        "setelah cuti", "registrasi ulang setelah cuti"
    ],

    "KHS": [
        "khs", "kartu hasil studi",
        "hasil studi", "melihat nilai",
        "cek nilai", "nilai semester",
        "nilai kuliah", "transkrip nilai"
    ],

    "KRS": [
        "krs", "kartu rencana studi",
        "isi krs", "mengisi krs",
        "pengisian krs", "ambil mata kuliah",
        "memilih mata kuliah", "rencana studi",
        "kontrak mata kuliah"
    ],

    "UKT": [
        "ukt", "uang kuliah tunggal",
        "pembayaran kuliah", "biaya kuliah",
        "bayar kuliah", "tagihan kuliah",
        "cicilan kuliah", "keringanan ukt",
        "penurunan ukt"
    ],

    "CUTI_KULIAH": [
        "cuti kuliah", "cuti mahasiswa",
        "izin cuti", "berhenti kuliah sementara",
        "mengajukan cuti"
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
    ]
}


# ==========================================
# 8. DETEKSI INTENT DARI KATA KUNCI
# ==========================================

def detect_keyword(question):

    text = normalize_text(question)

    available_intents = set(kb["intent"].unique())

    for intent, keywords in keyword_intents.items():

        if intent not in available_intents:
            continue

        for keyword in keywords:

            keyword = normalize_text(keyword)

            if f" {keyword} " in f" {text} ":
                return intent

    return None


# ==========================================
# 9. MENGAMBIL JAWABAN DARI KNOWLEDGE BASE
# ==========================================

def get_answer(intent):

    result = kb[kb["intent"] == str(intent).strip().upper()]

    if result.empty:
        return None, None

    answer = result.iloc[0]["answer"]

    source = (
        result.iloc[0]["source_url"]
        if "source_url" in kb.columns
        else None
    )

    return answer, source


# ==========================================
# 10. TAMPILAN UTAMA CHATBOT
# ==========================================

st.title("🎓 Chatbot Akademik UIN Raden Intan Lampung")

st.write(
    "Selamat datang di Chatbot Akademik UIN Raden Intan Lampung. "
    "Silakan tanyakan berbagai informasi mengenai layanan akademik "
    "universitas dan Fakultas Sains dan Teknologi (FST)."
)

st.info(
    "Anda dapat bertanya menggunakan bahasa sehari-hari. "
    "Chatbot akan membantu mengenali maksud pertanyaan Anda."
)

st.divider()


# ==========================================
# 11. FORM PERTANYAAN
# ==========================================

with st.form("form_pertanyaan"):

    question = st.text_input(
        "Masukkan pertanyaan Anda:",
        placeholder="Contoh: Bagaimana kalau saya ingin mengurus KRS?"
    )

    submitted = st.form_submit_button(
        "Kirim Pertanyaan",
        use_container_width=True
    )


# ==========================================
# 12. PROSES PERTANYAAN
# ==========================================

if submitted:

    if not question.strip():

        st.warning("Silakan masukkan pertanyaan terlebih dahulu.")

    else:

        predicted_intent = None
        confidence = 0.0

        # Tahap pertama: deteksi kata kunci

        keyword_result = detect_keyword(question)

        if keyword_result is not None:

            predicted_intent = keyword_result
            confidence = 1.0

        else:

            # Tahap kedua: menggunakan model machine learning

            try:

                probabilities = model.predict_proba([question])[0]

                predicted_index = probabilities.argmax()

                confidence = float(
                    probabilities[predicted_index]
                )

                predicted_intent = str(
                    model.classes_[predicted_index]
                ).strip().upper()

            except Exception:

                try:

                    predicted_intent = str(
                        model.predict([question])[0]
                    ).strip().upper()

                    confidence = 0.25

                except Exception as e:

                    st.error("Model gagal memproses pertanyaan.")
                    st.code(str(e))
                    st.stop()

        # ==========================================
        # 13. MENAMPILKAN JAWABAN
        # ==========================================

        st.subheader("💬 Jawaban Chatbot")

        batas_confidence = 0.20

        answer = None
        source = None

        if confidence >= batas_confidence:

            answer, source = get_answer(predicted_intent)

        # Jika intent tidak ditemukan, gunakan FALLBACK

        if answer is None or not str(answer).strip():

            answer, source = get_answer("FALLBACK")

        # Jika FALLBACK tidak tersedia

        if answer is None or not str(answer).strip():

            answer = (
                "Maaf, informasi tersebut belum tersedia "
                "dalam basis pengetahuan chatbot. "
                "Silakan menghubungi bagian akademik "
                "Fakultas Sains dan Teknologi untuk informasi lebih lanjut."
            )

            source = None

        st.success(answer)

        # Menampilkan sumber informasi

        if source is not None and pd.notna(source):

            source = str(source).strip()

            if source.startswith(("http://", "https://")):

                st.markdown(
                    f"**Sumber informasi:** [Buka sumber]({source})"
                )

        # Menampilkan informasi kategori

        if confidence >= batas_confidence and answer:

            st.caption(
                f"Kategori pertanyaan: {predicted_intent}"
            )

        # Contoh pertanyaan lanjutan

        st.divider()

        st.markdown("**Contoh pertanyaan lainnya:**")

        st.write("- Bagaimana cara mengisi KRS?")
        st.write("- Bagaimana cara melihat nilai KHS?")
        st.write("- Bagaimana prosedur pembayaran UKT?")
        st.write("- Bagaimana cara mengajukan cuti kuliah?")
        st.write("- Bagaimana cara mendapatkan surat izin magang?")
        st.write("- Apa saja layanan akademik yang tersedia di FST?")


# ==========================================
# 14. INFORMASI APLIKASI
# ==========================================

st.divider()

st.caption(
    "Chatbot Akademik UIN Raden Intan Lampung | "
    "Fakultas Sains dan Teknologi"
)
