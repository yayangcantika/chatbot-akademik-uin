

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Chatbot Akademik UIN Raden Intan Lampung",
    page_icon="🎓",
    layout="centered"
)

# Memuat model
@st.cache_resource
def load_model():
    return joblib.load("model_chatbot.pkl")

# Memuat knowledge base
@st.cache_data
def load_knowledge_base():
    data = pd.read_csv("knowledge_base_chatbot_uin_fst.csv")
    data.columns = data.columns.str.strip()
    data["intent"] = data["intent"].astype(str).str.strip()
    return data

model = load_model()
kb = load_knowledge_base()

# Judul aplikasi
st.title("🎓 Chatbot Akademik UIN Raden Intan Lampung")

st.write(
    "Silakan tanyakan informasi seputar layanan akademik "
    "Universitas dan Fakultas Sains dan Teknologi (FST)."
)

st.divider()

# Form pertanyaan
with st.form("form_pertanyaan"):
    question = st.text_input(
        "Masukkan pertanyaan Anda:",
        placeholder="Contoh: Bagaimana cara mengisi KRS?"
    )

    submitted = st.form_submit_button("Kirim")

if submitted:

    if not question.strip():
        st.warning("Silakan masukkan pertanyaan terlebih dahulu.")

    else:
        # Prediksi intent dan tingkat keyakinan
        try:
            probabilities = model.predict_proba([question])
            confidence = probabilities.max()
            predicted_index = probabilities.argmax()
            predicted_intent = model.classes_[predicted_index]

        except Exception:
            confidence = 0
            predicted_intent = None

        # Batas keyakinan model
        batas_confidence = 0.35

        st.subheader("Jawaban")

        if confidence < batas_confidence or predicted_intent is None:

            st.info(
                "Maaf, saya belum dapat mengenali maksud pertanyaan Anda "
                "dengan cukup tepat."
            )

            st.write(
                "Silakan coba gunakan kalimat yang lebih spesifik, "
                "misalnya menyebutkan layanan atau urusan akademik "
                "yang ingin ditanyakan."
            )

            st.write(
                "**Contoh pertanyaan:**"
            )

            st.write("- Bagaimana cara mengisi KRS?")
            st.write("- Bagaimana cara melihat nilai KHS?")
            st.write("- Bagaimana prosedur pembayaran UKT?")
            st.write("- Di mana mendapatkan informasi cuti kuliah?")

        else:

            result = kb[kb["intent"] == predicted_intent]

            if not result.empty:

                answer = result.iloc[0]["answer"]
                source = result.iloc[0]["source_url"]

                st.write(answer)

                if pd.notna(source) and str(source).strip():
                    st.markdown(
                        f"**Sumber informasi:** [Buka sumber]({source})"
                    )

            else:

                st.info(
                    "Informasi tersebut belum tersedia dalam "
                    "basis pengetahuan chatbot."
                )

st.divider()

st.caption(
    "Chatbot Akademik UIN Raden Intan Lampung | "
    "Fakultas Sains dan Teknologi"
)
