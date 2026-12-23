
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="Klasifikasi Penyakit Tanaman Tomat",
    page_icon="🍅",
    layout="centered"
)

# ==========================================
# CSS / TAMPILAN
# ==========================================

st.markdown("""
<style>
    html, body, [class*="css"] {
        font-family: "Times New Roman", serif;
    }

    .stApp {
        background-color: #ffffff;
    }

    h1, h2, h3 {
        color: #276749;
        font-family: "Times New Roman", serif;
    }

    p, label, div {
        font-family: "Times New Roman", serif;
    }

    .judul {
        text-align: center;
        color: #276749;
        font-size: 34px;
        font-weight: bold;
    }

    .deskripsi {
        text-align: center;
        color: #555555;
        font-size: 18px;
    }

    .hasil {
        background-color: #e8f5e9;
        padding: 18px;
        border-radius: 10px;
        border-left: 5px solid #4caf50;
        margin-top: 15px;
    }

    .hasil-utama {
        color: #276749;
        font-size: 23px;
        font-weight: bold;
    }

/* Warna teks utama */
.stApp,
.stApp p,
.stApp label,
.stApp span,
.stApp div,
.stMarkdown,
.stMarkdown p {
    color: #333333;
}

/* Judul tetap hijau tua */
h1, h2, h3, .judul {
    color: #276749 !important;
}

/* Deskripsi */
.deskripsi {
    color: #444444 !important;
}

/* Teks input dan pilihan */
.stTextInput input,
.stSelectbox div,
.stFileUploader,
.stRadio label {
    color: #333333 !important;
}
    
</style>
""", unsafe_allow_html=True)

# ==========================================
# MEMUAT MODEL
# ==========================================

@st.cache_resource
def load_models():
    model_daun = tf.keras.models.load_model(
        "model_daun_tomat.keras"
    )

    model_buah = tf.keras.models.load_model(
        "model_buah_tomat.keras"
    )

    return model_daun, model_buah

model_daun, model_buah = load_models()

# ==========================================
# DAFTAR KELAS
# ==========================================

kelas_daun = [
    "Early_blight",
    "Late_blight",
    "Yellow_Leaf_Curl_Virus",
    "healthy"
]

kelas_buah = [
    "Target_Spot_Fruits",
    "Tomato__Healthy",
    "Tomato__Rotten"
]

# ==========================================
# JUDUL APLIKASI
# ==========================================

st.markdown(
    '<div class="judul">🍅 Klasifikasi Penyakit Tanaman Tomat</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="deskripsi">Sistem klasifikasi penyakit tanaman tomat '
    'menggunakan metode MobileNetV2.</div>',
    unsafe_allow_html=True
)

st.divider()

# ==========================================
# PILIH JENIS KLASIFIKASI
# ==========================================

jenis = st.selectbox(
    "Pilih jenis gambar yang akan diklasifikasikan:",
    ["Daun Tomat", "Buah Tomat"]
)

st.write("Unggah gambar daun atau buah tomat untuk memulai klasifikasi.")

file_gambar = st.file_uploader(
    "Pilih gambar",
    type=["jpg", "jpeg", "png"]
)

# ==========================================
# PROSES KLASIFIKASI
# ==========================================

if file_gambar is not None:

    gambar = Image.open(file_gambar).convert("RGB")

    st.image(
        gambar,
        caption="Gambar yang diunggah",
        use_container_width=True
    )

    if st.button("Klasifikasikan Gambar", use_container_width=True):

        # Menentukan model dan kelas
        if jenis == "Daun Tomat":
            model = model_daun
            daftar_kelas = kelas_daun
        else:
            model = model_buah
            daftar_kelas = kelas_buah

        # Mengubah ukuran dan memproses gambar
        gambar_input = gambar.resize((224, 224))
        array_gambar = np.array(gambar_input, dtype=np.float32)

        array_gambar = np.expand_dims(array_gambar, axis=0)
        array_gambar = preprocess_input(array_gambar)

        # Prediksi
        prediksi = model.predict(array_gambar, verbose=0)[0]

        indeks_prediksi = np.argmax(prediksi)
        hasil_prediksi = daftar_kelas[indeks_prediksi]
        probabilitas = prediksi[indeks_prediksi] * 100

        # Menampilkan hasil utama
        st.markdown("---")
        st.subheader("Hasil Klasifikasi")

        st.markdown(
            f"""
            <div class="hasil">
                <div class="hasil-utama">{hasil_prediksi}</div>
                <p>Persentase keyakinan model: <b>{probabilitas:.2f}%</b></p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # Menampilkan seluruh probabilitas kelas
        st.subheader("Persentase Probabilitas Setiap Kelas")

        for i, nama_kelas in enumerate(daftar_kelas):
            persentase = prediksi[i] * 100

            st.write(
                f"**{nama_kelas}**: {persentase:.2f}%"
            )

st.divider()

st.markdown(
    "<center>© 2026 | Klasifikasi Penyakit Tanaman Tomat "
    "menggunakan MobileNetV2</center>",
    unsafe_allow_html=True
)
