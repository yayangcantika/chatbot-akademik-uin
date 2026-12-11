
import streamlit as st
import pandas as pd
import joblib
import os

# ==========================================
# KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Chatbot Akademik UIN Raden Intan Lampung",
    page_icon="logo_uin.png",
    layout="centered"
)

# ==========================================
# MEMUAT LOGO
# ==========================================

if os.path.exists("logo_uin.png"):
    st.image("logo_uin.png", width=115)

# ==========================================
# MEMUAT MODEL CHATBOT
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

    data["intent"] = data["intent"].astype(str).str.strip()

    return data


# ==========================================
# INISIALISASI MODEL DAN DATA
# ==========================================

try:
    model = load_model()
    kb = load_knowledge_base()

except Exception as e:
    st.error("Terjadi kesalahan saat memuat model atau dataset.")
    st.code(str(e))
    st.stop()


# ==========================================
# TAMPILAN UTAMA
# ==========================================

st.title("Chatbot Akademik UIN Raden Intan Lampung")

st.write(
    "Selamat datang di Chatbot Akademik UIN Raden Intan Lampung. "
    "Silakan tanyakan informasi seputar layanan akademik "
    "universitas dan Fakultas Sains dan Teknologi (FST)."
)

st.divider()


# ==========================================
# PENGENALAN KATA KUNCI
# ==========================================

keyword_intents = {
    "KHS": [
        "khs",
        "kartu hasil studi",
        "melihat nilai",
        "cek nilai",
        "lihat nilai",
        "hasil studi"
    ],

    "KRS": [
        "krs",
        "kartu rencana studi",
        "mengisi krs",
        "isi krs",
        "pengisian krs"
    ],

    "PERUBAHAN_KRS": [
        "perubahan krs",
        "mengubah krs",
        "ubah krs",
        "mengganti krs"
    ],

    "UKT": [
        "ukt",
        "uang kuliah tunggal",
        "pembayaran kuliah",
        "biaya kuliah"
    ],

    "MAGANG": [
        "magang",
        "kerja praktik",
        "kerja praktek",
        "praktik kerja"
    ],

    "CUTI": [
        "cuti kuliah",
        "cuti mahasiswa",
        "izin cuti",
        "berhenti kuliah sementara"
    ]
}


def detect_keyword(question):

    text = question.lower().strip()

    # Prioritaskan kategori yang lebih spesifik
    priority = [
        "PERUBAHAN_KRS",
        "KHS",
        "KRS",
        "UKT",
        "MAGANG",
        "CUTI"
    ]

    available_intents = kb["intent"].unique()

    for intent in priority:

        if intent not in available_intents:
            continue

        for keyword in keyword_intents[intent]:

            if keyword in text:
                return intent

    return None


# ==========================================
# PROSES PERTANYAAN
# ==========================================

with st.form("form_pertanyaan"):

    question = st.text_input(
        "Masukkan pertanyaan Anda:",
        placeholder="Contoh: Bagaimana cara melihat nilai KHS?"
    )

    submitted = st.form_submit_button("Kirim")


if submitted:

    if not question.strip():

        st.warning("Silakan masukkan pertanyaan terlebih dahulu.")

    else:

        predicted_intent = None
        confidence = 0

        # Pertama, periksa kata kunci
        keyword_result = detect_keyword(question)

        if keyword_result is not None:

            predicted_intent = keyword_result
            confidence = 1.0

        else:

            # Jika tidak ditemukan, gunakan model machine learning
            try:

                probabilities = model.predict_proba([question])[0]

                predicted_index = probabilities.argmax()

                confidence = float(probabilities[predicted_index])

                predicted_intent = model.classes_[predicted_index]

            except Exception as e:

                st.error("Model gagal memproses pertanyaan.")
                st.code(str(e))
                st.stop()

        # Batas confidence
        batas_confidence = 0.15

        st.subheader("Jawaban")

        if confidence < batas_confidence:

            st.info(
                "Maaf, saya belum dapat mengenali maksud pertanyaan Anda "
                "dengan cukup tepat."
            )

            st.write(
                "Silakan gunakan kalimat yang lebih spesifik "
                "atau sebutkan layanan akademik yang ingin ditanyakan."
            )

            st.markdown("**Contoh pertanyaan:**")

            st.write("- Bagaimana cara mengisi KRS?")
            st.write("- Bagaimana cara melihat nilai KHS?")
            st.write("- Bagaimana prosedur pembayaran UKT?")
            st.write("- Bagaimana prosedur cuti kuliah?")
            st.write("- Bagaimana informasi mengenai magang?")

        else:

            result = kb[kb["intent"] == predicted_intent]

            if not result.empty:

                answer = result.iloc[0]["answer"]

                source = result.iloc[0]["source_url"]

                st.success(answer)

                if pd.notna(source) and str(source).strip():

                    st.markdown(
                        f"**Sumber informasi:** [Buka sumber]({source})"
                    )

            else:

                st.info(
                    "Maaf, informasi tersebut belum tersedia "
                    "dalam basis pengetahuan chatbot."
                )


# ==========================================
# INFORMASI APLIKASI
# ==========================================

st.divider()

st.caption(
    "Chatbot Akademik UIN Raden Intan Lampung | "
    "Fakultas Sains dan Teknologi"
)
