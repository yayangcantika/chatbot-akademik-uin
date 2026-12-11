
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Chatbot Akademik UIN Raden Intan Lampung",
    page_icon="🎓",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("model_chatbot.pkl")

@st.cache_data
def load_knowledge_base():
    return pd.read_csv("knowledge_base_chatbot_uin_fst.csv")

model = load_model()
kb = load_knowledge_base()

st.title("🎓 Chatbot Akademik UIN Raden Intan Lampung")
st.write(
    "Silakan tanyakan informasi seputar layanan akademik "
    "universitas dan Fakultas Sains dan Teknologi (FST)."
)

question = st.text_input(
    "Masukkan pertanyaan Anda:",
    placeholder="Contoh: Bagaimana cara mengisi KRS?"
)

if st.button("Kirim"):
    if not question.strip():
        st.warning("Silakan masukkan pertanyaan terlebih dahulu.")
    else:
        predicted_intent = model.predict([question])[0]

        result = kb[kb["intent"] == predicted_intent]

        if not result.empty:
            answer = result.iloc[0]["answer"]
            source = result.iloc[0]["source_url"]

            st.subheader("Jawaban")
            st.write(answer)

            if pd.notna(source) and str(source).strip():
                st.markdown(f"**Sumber informasi:** [Buka sumber]({source})")
        else:
            st.info(
                "Maaf, informasi tersebut belum tersedia dalam "
                "basis pengetahuan chatbot."
            )
