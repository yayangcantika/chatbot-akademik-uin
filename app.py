
import streamlit as st
import pandas as pd
import joblib
import os
import re
import unicodedata
import html

# =====================================================
# 1. KONFIGURASI APLIKASI
# =====================================================

st.set_page_config(
    page_title="Chatbot Akademik | UIN Raden Intan Lampung",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# 2. CUSTOM CSS - DESAIN MODERN
# =====================================================

st.markdown("""
<style>

/* Background utama */
.stApp {
    background: #f4f7f5;
}

/* Hilangkan header bawaan */
header[data-testid="stHeader"] {
    background: transparent;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #103f30 0%,
        #176044 100%
    );
}

section[data-testid="stSidebar"] * {
    color: white !important;
}

/* Judul */
.main-title {
    color: #174c38;
    font-size: 34px;
    font-weight: 800;
    margin-bottom: 5px;
}

.subtitle {
    color: #64756b;
    font-size: 15px;
    line-height: 1.7;
}

/* Header */
.header-card {
    background: linear-gradient(
        120deg,
        #104b36,
        #237a54
    );
    padding: 30px;
    border-radius: 20px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px rgba(16,75,54,0.12);
}

.header-card h1 {
    color: white;
    font-size: 29px;
    margin-bottom: 8px;
}

.header-card p {
    color: #e2f2e9;
    font-size: 14px;
}

/* Kartu layanan */
.service-card {
    background: white;
    padding: 19px;
    border-radius: 15px;
    border: 1px solid #e5ece7;
    min-height: 115px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.025);
}

.service-card h4 {
    color: #17553b;
    font-size: 16px;
    margin-bottom: 7px;
}

.service-card p {
    color: #738078;
    font-size: 12px;
    line-height: 1.5;
}

/* Informasi */
.info-card {
    background: #e8f3ec;
    border-left: 4px solid #258052;
    padding: 15px;
    border-radius: 10px;
    color: #24543d;
    font-size: 13px;
}

/* Tombol */
.stButton > button {
    border-radius: 10px;
    border: 1px solid #dce8df;
    background: white;
    color: #17553b;
    font-weight: 600;
    transition: 0.2s;
    min-height: 43px;
}

.stButton > button:hover {
    background: #e9f4ed;
    border-color: #258052;
    color: #104b36;
}

/* Tombol kirim */
.stChatInput {
    border-color: #cbded0;
}

/* Chat */
[data-testid="stChatMessage"] {
    border-radius: 15px;
    padding: 12px;
}

/* Footer */
.footer {
    text-align: center;
    color: #829087;
    font-size: 12px;
    padding: 20px 0;
    border-top: 1px solid #e3eae5;
    margin-top: 35px;
}

/* Badge */
.status-badge {
    display: inline-block;
    background: #d9f3e2;
    color: #176044;
    padding: 6px 13px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 700;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. MEMUAT MODEL DAN KNOWLEDGE BASE
# =====================================================

@st.cache_resource
def load_model():
    return joblib.load("model_chatbot.pkl")


@st.cache_data
def load_knowledge_base():

    data = pd.read_csv("knowledge_base_chatbot_uin_fst.csv")

    data.columns = data.columns.str.strip()

    required_columns = ["intent", "answer"]

    for column in required_columns:
        if column not in data.columns:
            raise ValueError(
                f"Kolom {column} tidak ditemukan dalam CSV."
            )

    data["intent"] = (
        data["intent"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    data["answer"] = data["answer"].fillna("")

    if "source_url" not in data.columns:
        data["source_url"] = ""

    return data


try:
    model = load_model()
    kb = load_knowledge_base()

except Exception as e:

    st.error("Terjadi kesalahan saat memuat aplikasi.")

    st.code(str(e))

    st.stop()


# =====================================================
# 4. NORMALISASI TEKS
# =====================================================

def normalize_text(text):

    text = str(text).lower().strip()

    text = unicodedata.normalize("NFKC", text)

    text = re.sub(r"[^a-z0-9\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    return text.strip()


# =====================================================
# 5. KAMUS KATA KUNCI
# =====================================================

keyword_intents = {

    "SALAM": [
        "halo",
        "hai",
        "assalamualaikum",
        "selamat pagi",
        "selamat siang",
        "selamat sore",
        "selamat malam"
    ],

    "KRS": [
        "kartu rencana studi",
        "pengisian krs",
        "mengisi krs",
        "isi krs",
        "ambil mata kuliah",
        "memilih mata kuliah",
        "rencana studi",
        "krs"
    ],

    "KHS": [
        "kartu hasil studi",
        "melihat nilai",
        "cek nilai",
        "nilai semester",
        "hasil studi",
        "nilai kuliah",
        "khs"
    ],

    "PERUBAHAN_KRS": [
        "perubahan krs",
        "mengubah krs",
        "ubah krs",
        "ganti krs",
        "revisi krs",
        "hapus mata kuliah",
        "tambah mata kuliah"
    ],

    "UKT": [
        "uang kuliah tunggal",
        "pembayaran kuliah",
        "biaya kuliah",
        "bayar kuliah",
        "tagihan kuliah",
        "keringanan ukt",
        "penurunan ukt",
        "ukt"
    ],

    "CUTI_KULIAH": [
        "cuti kuliah",
        "cuti mahasiswa",
        "mengajukan cuti",
        "izin cuti",
        "berhenti kuliah sementara",
        "cuti"
    ],

    "AKTIF_KEMBALI": [
        "aktif kembali",
        "mengaktifkan kembali",
        "kembali kuliah",
        "setelah cuti",
        "habis cuti"
    ],

    "KALENDER_AKADEMIK": [
        "kalender akademik",
        "jadwal akademik",
        "jadwal kuliah",
        "awal semester",
        "akhir semester",
        "jadwal ujian"
    ],

    "BEASISWA": [
        "informasi beasiswa",
        "pendaftaran beasiswa",
        "syarat beasiswa",
        "bantuan pendidikan",
        "beasiswa"
    ],

    "PROFIL_FST": [
        "profil fst",
        "fakultas sains dan teknologi",
        "tentang fst",
        "jurusan fst",
        "program studi fst",
        "prodi fst"
    ],

    "LAYANAN_AKADEMIK_FST": [
        "layanan akademik",
        "pelayanan akademik",
        "administrasi akademik",
        "layanan fakultas",
        "bagian akademik"
    ],

    "SUKET_MASIH_KULIAH": [
        "surat masih kuliah",
        "surat aktif kuliah",
        "surat keterangan mahasiswa",
        "surat keterangan masih kuliah"
    ],

    "FORM_CUTI_FST": [
        "form cuti",
        "formulir cuti",
        "formulir permohonan cuti",
        "download form cuti"
    ],

    "FORM_AKTIF_KEMBALI_FST": [
        "form aktif kembali",
        "formulir aktif kembali",
        "form sk aktif kembali"
    ],

    "SURAT_IZIN_MAGANG": [
        "surat izin magang",
        "surat magang",
        "izin magang",
        "kerja praktik",
        "kerja praktek"
    ],

    "SURAT_RISET": [
        "surat riset",
        "surat penelitian",
        "izin penelitian",
        "surat izin penelitian"
    ],

    "SURAT_PRA_RISET": [
        "surat pra riset",
        "pra riset",
        "pra penelitian",
        "surat prariset"
    ],

    "FORM_NILAI_PPI": [
        "form nilai ppi",
        "formulir nilai ppi",
        "nilai ppi"
    ],

    "SURAT_KETERANGAN_LULUS": [
        "surat keterangan lulus",
        "suket lulus",
        "bukti kelulusan"
    ],

    "FORM_BEASISWA_FST": [
        "form beasiswa",
        "formulir beasiswa",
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

    "SURAT_SUMBA NGAN_BUKU": [
        "surat sumbangan buku",
        "sumbangan buku"
    ],

    "FORM_BEAS_UKT": [
        "form bebas ukt",
        "formulir bebas ukt"
    ],

    "SURAT_BERKELAKUAN_BAIK": [
        "surat berkelakuan baik",
        "surat kelakuan baik"
    ]
}


# =====================================================
# 6. DETEKSI INTENT DARI KATA KUNCI
# =====================================================

def detect_keyword(question):

    text = normalize_text(question)

    available_intents = set(kb["intent"].unique())

    # Kategori khusus diprioritaskan
    priority = [
        "PERUBAHAN_KRS",
        "FORM_AKTIF_KEMBALI_FST",
        "FORM_CUTI_FST",
        "FORM_BEASISWA_FST",
        "SURAT_BEBAS_PERPUS_PUSAT",
        "SURAT_BEBAS_PERPUS_FST",
        "SURAT_KETERANGAN_LULUS",
        "SURAT_IZIN_MAGANG",
        "SURAT_PRA_RISET",
        "SURAT_RISET",
        "FORM_NILAI_PPI",
        "SUKET_MASIH_KULIAH",
        "SURAT_BERKELAKUAN_BAIK",
        "FORM_BEAS_UKT",
        "SURAT_SUM BANGAN_BUKU",
        "KHS",
        "KRS",
        "UKT",
        "CUTI_KULIAH",
        "AKTIF_KEMBALI",
        "KALENDER_AKADEMIK",
        "BEASISWA",
        "PROFIL_FST",
        "LAYANAN_AKADEMIK_FST",
        "SALAM"
    ]

    for intent in priority:

        if intent not in available_intents:
            continue

        keywords = keyword_intents.get(intent, [])

        for keyword in keywords:

            keyword = normalize_text(keyword)

            # Kata tunggal memakai batas kata
            pattern = r"(?<!\w)" + re.escape(keyword) + r"(?!\w)"

            if re.search(pattern, text):

                return intent

    return None


# =====================================================
# 7. PREDIKSI DENGAN MACHINE LEARNING
# =====================================================

def predict_intent(question):

    # Prioritas pertama: pencocokan kata kunci
    keyword_result = detect_keyword(question)

    if keyword_result is not None:

        return keyword_result, 1.0

    # Jika tidak ditemukan, gunakan model ML
    try:

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba([question])[0]

            predicted_index = probabilities.argmax()

            confidence = float(probabilities[predicted_index])

            predicted_intent = str(
                model.classes_[predicted_index]
            ).strip().upper()

            return predicted_intent, confidence

        else:

            predicted_intent = str(
                model.predict([question])[0]
            ).strip().upper()

            return predicted_intent, 1.0

    except Exception:

        return None, 0.0


# =====================================================
# 8. MENGAMBIL JAWABAN DARI KNOWLEDGE BASE
# =====================================================

def get_answer(question):

    predicted_intent, confidence = predict_intent(question)

    batas_confidence = 0.25

    if predicted_intent is None:

        return (
            "Maaf, saya belum dapat mengenali pertanyaan tersebut. "
            "Silakan tanyakan kembali mengenai layanan akademik "
            "UIN Raden Intan Lampung atau Fakultas Sains dan Teknologi.",
            None
        )

    # Periksa tingkat keyakinan model
    if confidence < batas_confidence:

        return (
            "Maaf, saya belum dapat mengenali maksud pertanyaan "
            "dengan cukup tepat. Silakan coba gunakan istilah "
            "layanan akademik yang lebih sesuai, seperti KRS, KHS, "
            "UKT, cuti kuliah, beasiswa, atau layanan administrasi.",
            None
        )

    result = kb[
        kb["intent"] == predicted_intent
    ]

    if result.empty:

        return (
            "Maaf, informasi tersebut belum tersedia dalam "
            "basis pengetahuan chatbot.",
            None
        )

    row = result.iloc[0]

    answer = str(row["answer"]).strip()

    source = row["source_url"]

    if not answer:

        answer = (
            "Maaf, jawaban untuk informasi tersebut belum tersedia."
        )

    if pd.isna(source) or not str(source).strip():

        source = None

    else:

        source = str(source).strip()

    return answer, source


# =====================================================
# 9. MENGELOLA RIWAYAT CHAT
# =====================================================

if "messages" not in st.session_state:

    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Assalamualaikum! Selamat datang di Chatbot "
                "Akademik UIN Raden Intan Lampung. 🎓\n\n"
                "Saya siap membantu Anda memperoleh informasi "
                "seputar layanan akademik universitas dan "
                "Fakultas Sains dan Teknologi."
            ),
            "source": None
        }
    ]


def send_question(question):

    st.session_state.messages.append({
        "role": "user",
        "content": question,
        "source": None
    })

    answer, source = get_answer(question)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "source": source
    })


# =====================================================
# 10. SIDEBAR
# =====================================================

with st.sidebar:

    if os.path.exists("logo_uin.png"):

        st.image(
            "logo_uin.png",
            width=115
        )

    st.markdown(
        "<h3 style='color:white;'>UIN RADEN INTAN</h3>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='color:#d5eadc;'>"
        "Chatbot Akademik Digital"
        "</p>",
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 📚 Layanan Akademik")

    services = [
        "📘 Kartu Rencana Studi (KRS)",
        "📗 Kartu Hasil Studi (KHS)",
        "💳 Pembayaran UKT",
        "📅 Kalender Akademik",
        "🎓 Informasi Beasiswa",
        "📝 Pengajuan Cuti",
        "🔄 Aktif Kembali",
        "🏢 Administrasi Fakultas",
        "🔬 Surat Izin Magang dan Riset"
    ]

    for service in services:

        st.markdown(
            f"<p style='font-size:13px;'>{service}</p>",
            unsafe_allow_html=True
        )

    st.divider()

    st.markdown("### ℹ️ Tentang Chatbot")

    st.markdown(
        """
        <p style="font-size:13px;line-height:1.7;">
        Chatbot Akademik merupakan asisten digital
        yang membantu mahasiswa memperoleh informasi
        akademik secara lebih mudah dan cepat.
        </p>
        """,
        unsafe_allow_html=True
    )

    if st.button("🗑️ Hapus Riwayat Percakapan", use_container_width=True):

        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Halo! Selamat datang kembali di "
                    "Chatbot Akademik UIN Raden Intan Lampung. 🎓"
                ),
                "source": None
            }
        ]

        st.rerun()


# =====================================================
# 11. HEADER UTAMA
# =====================================================

left, right = st.columns([1, 5])

with left:

    if os.path.exists("logo_uin.png"):

        st.image(
            "logo_uin.png",
            width=100
        )

    else:

        st.markdown("# 🎓")

with right:

    st.markdown(
        """
        <div style="padding-top:8px;">
            <div class="main-title">
                Chatbot Akademik
            </div>
            <div class="subtitle">
                UNIVERSITAS ISLAM NEGERI RADEN INTAN LAMPUNG
                <br>
                Fakultas Sains dan Teknologi
            </div>
            <br>
            <span class="status-badge">
                ● SISTEM AKTIF
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )


st.write("")


# =====================================================
# 12. WELCOME BANNER
# =====================================================

st.markdown(
    """
    <div class="header-card">
        <h1>Assalamualaikum! 👋</h1>
        <h2 style="color:white;margin-top:0;">
            Selamat Datang di Layanan Akademik Digital
        </h2>
        <p>
            Temukan informasi akademik dengan lebih mudah.
            Tanyakan seputar KRS, KHS, UKT, beasiswa,
            administrasi, dan layanan akademik lainnya.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# =====================================================
# 13. KARTU LAYANAN
# =====================================================

st.markdown(
    """
    <h3 style="color:#174c38;">
        ✨ Layanan yang Tersedia
    </h3>
    <p style="color:#738078;font-size:14px;">
        Beberapa kategori informasi yang dapat Anda tanyakan.
    </p>
    """,
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

services_cards = [
    (
        col1,
        "📘",
        "KRS dan KHS",
        "Informasi pengisian KRS, perubahan KRS, dan hasil studi."
    ),
    (
        col2,
        "💳",
        "Pembayaran UKT",
        "Informasi pembayaran dan administrasi biaya kuliah."
    ),
    (
        col3,
        "🎓",
        "Beasiswa",
        "Informasi layanan dan pengajuan beasiswa."
    )
]

for col, icon, title, description in services_cards:

    with col:

        st.markdown(
            f"""
            <div class="service-card">
                <h2>{icon}</h2>
                <h4>{title}</h4>
                <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True
        )


st.write("")


# =====================================================
# 14. PERTANYAAN POPULER
# =====================================================

st.markdown(
    """
    <h3 style="color:#174c38;">
        💡 Pertanyaan Populer
    </h3>
    """,
    unsafe_allow_html=True
)

popular_questions = [
    "Bagaimana cara mengisi KRS?",
    "Bagaimana cara melihat nilai KHS?",
    "Bagaimana prosedur pembayaran UKT?",
    "Bagaimana prosedur cuti kuliah?",
    "Bagaimana cara mengajukan beasiswa?",
    "Bagaimana prosedur izin magang?"
]

qcol1, qcol2 = st.columns(2)

for index, question in enumerate(popular_questions):

    target_col = qcol1 if index % 2 == 0 else qcol2

    with target_col:

        if st.button(
            question,
            key=f"popular_{index}",
            use_container_width=True
        ):

            send_question(question)

            st.rerun()


st.divider()


# =====================================================
# 15. RUANG CHAT
# =====================================================

st.markdown(
    """
    <h3 style="color:#174c38;">
        💬 Ruang Percakapan
    </h3>
    <p style="color:#738078;font-size:13px;">
        Silakan tuliskan pertanyaan Anda pada kolom di bawah.
    </p>
    """,
    unsafe_allow_html=True
)


# Menampilkan seluruh riwayat chat
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("source"):

            st.markdown(
                f"**Sumber informasi:** "
                f"[Buka sumber]({message['source']})"
            )


# Input pertanyaan
question = st.chat_input(
    "Ketik pertanyaan akademik Anda di sini..."
)

if question:

    if question.strip():

        send_question(question.strip())

        st.rerun()


# =====================================================
# 16. FOOTER
# =====================================================

st.markdown(
    """
    <div class="footer">
        <b>CHATBOT AKADEMIK</b>
        <br>
        Universitas Islam Negeri Raden Intan Lampung
        <br>
        Fakultas Sains dan Teknologi
        <br><br>
        © 2026 | Layanan Informasi Akademik Digital
    </div>
    """,
    unsafe_allow_html=True
)
