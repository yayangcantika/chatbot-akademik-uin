
import streamlit as st
import pandas as pd
import os
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. KONFIGURASI APLIKASI
# ==========================================

st.set_page_config(
    page_title="Chatbot Akademik UIN Raden Intan Lampung",
    page_icon="🎓",
    layout="centered"
)


# ==========================================
# 2. MEMUAT LOGO
# ==========================================

if os.path.exists("logo_uin.png"):
    st.image("logo_uin.png", width=110)


# ==========================================
# 3. MEMUAT KNOWLEDGE BASE
# ==========================================

@st.cache_data
def load_knowledge_base():

    data = pd.read_csv("knowledge_base_chatbot_uin_fst.csv")

    data.columns = data.columns.str.strip()

    data["intent"] = data["intent"].fillna("").astype(str).str.strip()

    data["answer"] = data["answer"].fillna("").astype(str).str.strip()

    if "source_url" not in data.columns:
        data["source_url"] = ""

    if "keywords" not in data.columns:
        data["keywords"] = ""

    # Baris fallback tidak digunakan sebagai dokumen pencarian
    data = data[
        (data["intent"].str.upper() != "FALLBACK") &
        (data["answer"] != "")
    ].reset_index(drop=True)

    return data


# ==========================================
# 4. NORMALISASI TEKS
# ==========================================

def normalize_text(text):

    text = str(text).lower()

    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# 5. MEMBANGUN MESIN PENCARIAN
# ==========================================

@st.cache_resource
def build_search_engine(documents):

    # Pencarian berdasarkan kata dan rangkaian kata
    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=10000
    )

    # Pencarian berdasarkan potongan karakter
    char_vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        sublinear_tf=True,
        max_features=15000
    )

    word_matrix = word_vectorizer.fit_transform(documents)

    char_matrix = char_vectorizer.fit_transform(documents)

    return (
        word_vectorizer,
        char_vectorizer,
        word_matrix,
        char_matrix
    )


# ==========================================
# 6. MEMUAT DATA DAN MESIN PENCARIAN
# ==========================================

try:

    kb = load_knowledge_base()

    if kb.empty:
        st.error("Knowledge base belum memiliki informasi.")
        st.stop()

    documents = []

    for _, row in kb.iterrows():

        document = (
            str(row["intent"]) + " " +
            str(row["answer"]) + " " +
            str(row["keywords"])
        )

        documents.append(normalize_text(document))

    word_vectorizer, char_vectorizer, word_matrix, char_matrix = (
        build_search_engine(tuple(documents))
    )

except Exception as e:

    st.error("Terjadi kesalahan saat memuat knowledge base.")

    st.code(str(e))

    st.stop()


# ==========================================
# 7. FUNGSI PENCARIAN INFORMASI
# ==========================================

def search_information(question, top_k=3):

    question = normalize_text(question)

    if not question:
        return pd.DataFrame()

    query_word = word_vectorizer.transform([question])

    query_char = char_vectorizer.transform([question])

    word_scores = cosine_similarity(
        query_word,
        word_matrix
    )[0]

    char_scores = cosine_similarity(
        query_char,
        char_matrix
    )[0]

    # Gabungkan dua jenis kemiripan
    scores = (
        0.65 * word_scores +
        0.35 * char_scores
    )

    results = kb.copy()

    results["similarity"] = scores

    results = results.sort_values(
        by="similarity",
        ascending=False
    )

    # Ambang awal, perlu diuji menggunakan pertanyaan nyata
    results = results[
        results["similarity"] >= 0.10
    ]

    return results.head(top_k)


# ==========================================
# 8. TAMPILAN UTAMA
# ==========================================

st.title("Chatbot Akademik UIN Raden Intan Lampung")

st.write(
    """
    Selamat datang di Chatbot Akademik UIN Raden Intan Lampung.

    Silakan tanyakan informasi mengenai layanan akademik
    universitas dan Fakultas Sains dan Teknologi (FST).
    """
)

st.divider()


# ==========================================
# 9. FORM PERTANYAAN
# ==========================================

with st.form("form_pertanyaan"):

    question = st.text_input(
        "Masukkan pertanyaan Anda:",
        placeholder="Contoh: Apa saja layanan akademik yang tersedia?"
    )

    submitted = st.form_submit_button(
        "Kirim",
        use_container_width=True
    )


# ==========================================
# 10. PROSES PENCARIAN DAN JAWABAN
# ==========================================

if submitted:

    if not question.strip():

        st.warning("Silakan masukkan pertanyaan terlebih dahulu.")

    else:

        st.subheader("Jawaban Chatbot")

        results = search_information(question, top_k=3)

        if not results.empty:

            # Tampilkan informasi yang relevan
            for index, row in results.iterrows():

                st.markdown(
                    f"### {row['intent'].replace('_', ' ').title()}"
                )

                st.write(row["answer"])

                source = row["source_url"]

                if pd.notna(source) and str(source).strip():

                    st.markdown(
                        f"**Sumber informasi:** [Buka sumber]({source})"
                    )

                st.divider()

        else:

            st.info(
                """
                Maaf, informasi tersebut belum ditemukan
                dalam basis pengetahuan chatbot.
                """
            )

            st.write(
                """
                Silakan tanyakan informasi lain seputar layanan
                akademik UIN Raden Intan Lampung atau hubungi
                bagian akademik Fakultas Sains dan Teknologi.
                """
            )


# ==========================================
# 11. CONTOH PERTANYAAN
# ==========================================

with st.expander("Contoh pertanyaan yang dapat diajukan"):

    st.write("- Bagaimana cara mengisi KRS?")
    st.write("- Bagaimana cara melihat hasil studi?")
    st.write("- Bagaimana prosedur pembayaran UKT?")
    st.write("- Apa saja layanan administrasi akademik FST?")
    st.write("- Bagaimana prosedur pengajuan cuti kuliah?")
    st.write("- Bagaimana cara mengurus surat izin magang?")
    st.write("- Di mana mendapatkan informasi beasiswa?")


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(
    "Chatbot Akademik UIN Raden Intan Lampung | "
    "Fakultas Sains dan Teknologi"
)
