import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow\.keras.applications.mobilenet_v2 import preprocess_input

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

\<style>     html, body, [class\*="css"] {         font-family: "Times New Roman", serif;     }      .stApp {         background-color: #ffffff;     }      h1, h2, h3 {         color: #276749;         font-family: "Times New Roman", serif;     }      p, label, div {         font-family: "Times New Roman", serif;     }      .judul {         text-align: center;         color: #276749;         font-size: 34px;         font-weight: bold;     }      .deskripsi {         text-align: center;         color: #555555;         font-size: 18px;     }      .hasil {         background-color: #e8f5e9;         padding: 18px;         border-radius: 10px;         border-left: 5px solid #4caf50;         margin-top: 15px;     }      .hasil-utama {         color: #276749;         font-size: 23px;         font-weight: bold;     }      .stApp,     .stApp p,     .stApp label,     .stApp span,     .stMarkdown,     .stMarkdown p {         color: #333333;     }      h1, h2, h3, .judul {         color: #276749 !important;     }      .deskripsi {         color: #444444 !important;     }      .stTextInput input,     .stSelectbox div,     .stFileUploader,     .stRadio label {         color: #333333 !important;     } \</style>

""", unsafe_allow_html=True)

# ==========================================

# MEMUAT MODEL

# ==========================================

@st.cache_resource
def load_models():
model_daun = tf.keras.models.load_model(
"model_daun_tomat.keras"
)

```
model_buah = tf.keras.models.load_model(
    "model_buah_tomat.keras"
)

return model_daun, model_buah
```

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

# INFORMASI DAN SOLUSI PENANGANAN

# ==========================================

informasi_daun = {
"Early_blight": {
"nama": "Early Blight (Bercak Kering Daun)",
"deskripsi": (
"Penyakit ini ditandai dengan munculnya bercak cokelat "
"pada daun, sering kali disertai pola lingkaran "
"konsentris. Penyakit dapat menyebabkan daun menguning "
"dan mengering."
),
"solusi": [
"Pangkas dan singkirkan daun yang terinfeksi.",
"Jaga kebersihan area di sekitar tanaman.",
"Hindari penyiraman yang membasahi permukaan daun.",
"Gunakan fungisida yang sesuai dengan petunjuk dan "
"aturan penggunaan apabila diperlukan."
]
},

```
"Late_blight": {
    "nama": "Late Blight (Hawar Daun)",
    "deskripsi": (
        "Penyakit hawar daun dapat menimbulkan bercak berwarna "
        "cokelat hingga kehitaman pada daun. Dalam kondisi "
        "lembap, bagian bawah daun dapat menunjukkan pertumbuhan "
        "jamur berwarna putih."
    ),
    "solusi": [
        "Segera singkirkan bagian tanaman yang terinfeksi.",
        "Hindari penyiraman langsung pada daun.",
        "Berikan jarak tanam yang cukup agar sirkulasi udara baik.",
        "Gunakan fungisida yang sesuai dengan petunjuk "
        "penggunaan apabila diperlukan."
    ]
},

"Yellow_Leaf_Curl_Virus": {
    "nama": "Yellow Leaf Curl Virus (Virus Keriting Daun Kuning)",
    "deskripsi": (
        "Penyakit ini dapat menyebabkan daun menguning, "
        "menggulung, dan pertumbuhan tanaman menjadi terhambat. "
        "Penyebarannya berkaitan dengan serangga kutu kebul."
    ),
    "solusi": [
        "Kendalikan populasi kutu kebul sebagai pembawa virus.",
        "Singkirkan tanaman yang terinfeksi berat untuk "
        "mengurangi sumber penularan.",
        "Gunakan bibit yang sehat.",
        "Lakukan pemantauan tanaman secara rutin."
    ]
},

"healthy": {
    "nama": "Daun Tomat Sehat",
    "deskripsi": (
        "Berdasarkan hasil prediksi model, daun tomat termasuk "
        "dalam kategori sehat dan tidak menunjukkan ciri "
        "penyakit yang dikenali oleh model."
    ),
    "solusi": [
        "Lakukan penyiraman secara teratur sesuai kebutuhan tanaman.",
        "Pastikan tanaman memperoleh sinar matahari yang cukup.",
        "Berikan nutrisi sesuai kebutuhan pertumbuhan tanaman.",
        "Periksa kondisi daun secara berkala untuk mendeteksi "
        "gejala penyakit sejak dini."
    ]
}
```

}

informasi_buah = {
"Target_Spot_Fruits": {
"nama": "Target Spot pada Buah Tomat",
"deskripsi": (
"Kategori ini menunjukkan gejala target spot pada buah "
"tomat, yang dapat ditandai dengan munculnya bercak "
"pada permukaan buah."
),
"solusi": [
"Pisahkan buah yang menunjukkan gejala bercak dari "
"buah yang sehat.",
"Jaga kebersihan area budidaya.",
"Hindari kelembapan berlebih pada tanaman.",
"Lakukan pemantauan kondisi buah secara berkala."
]
},

```
"Tomato__Healthy": {
    "nama": "Buah Tomat Sehat",
    "deskripsi": (
        "Berdasarkan hasil prediksi model, buah tomat termasuk "
        "dalam kategori sehat dan tidak menunjukkan ciri "
        "kerusakan yang dikenali oleh model."
    ),
    "solusi": [
        "Panen buah pada tingkat kematangan yang sesuai.",
        "Hindari benturan atau luka pada permukaan buah.",
        "Simpan buah di tempat yang bersih dan sesuai.",
        "Pisahkan buah sehat dari buah yang busuk atau rusak."
    ]
},

"Tomato__Rotten": {
    "nama": "Buah Tomat Busuk",
    "deskripsi": (
        "Kategori ini menunjukkan kondisi buah tomat yang "
        "mengalami pembusukan. Pembusukan dapat disebabkan "
        "oleh berbagai faktor, seperti infeksi mikroorganisme "
        "atau kerusakan selama penanganan dan penyimpanan."
    ),
    "solusi": [
        "Pisahkan buah yang busuk dari buah yang masih sehat.",
        "Buang buah yang telah mengalami pembusukan.",
        "Hindari luka dan benturan pada permukaan buah.",
        "Jaga kebersihan wadah serta tempat penyimpanan buah."
    ]
}
```

}

# ==========================================

# JUDUL APLIKASI

# ==========================================

st.markdown(
'\<div class="judul">🍅 Klasifikasi Penyakit Tanaman Tomat\</div>',
unsafe_allow_html=True
)

st.markdown(
'\<div class="deskripsi">Sistem klasifikasi penyakit tanaman tomat '
'menggunakan metode MobileNetV2.\</div>',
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

st.write(
"Unggah gambar daun atau buah tomat untuk memulai klasifikasi."
)

file_gambar = st.file_uploader(
"Pilih gambar",
type=["jpg", "jpeg", "png"]
)

# ==========================================

# PROSES KLASIFIKASI

# ==========================================

if file_gambar is not None:

```
gambar = Image.open(file_gambar).convert("RGB")

st.image(
    gambar,
    caption="Gambar yang diunggah",
    use_container_width=True
)

if st.button(
    "Klasifikasikan Gambar",
    use_container_width=True
):

    # Menentukan model dan kelas
    if jenis == "Daun Tomat":
        model = model_daun
        daftar_kelas = kelas_daun
        informasi = informasi_daun
    else:
        model = model_buah
        daftar_kelas = kelas_buah
        informasi = informasi_buah

    # Mengubah ukuran dan memproses gambar
    gambar_input = gambar.resize((224, 224))

    array_gambar = np.array(
        gambar_input,
        dtype=np.float32
    )

    array_gambar = np.expand_dims(
        array_gambar,
        axis=0
    )

    array_gambar = preprocess_input(array_gambar)

    # Prediksi
    prediksi = model.predict(
        array_gambar,
        verbose=0
    )[0]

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
            <p>Persentase probabilitas prediksi:
            <b>{probabilitas:.2f}%</b></p>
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

    # ==========================================
    # MENAMPILKAN INFORMASI DAN SOLUSI
    # ==========================================

    st.markdown("---")
    st.subheader("Informasi dan Saran Penanganan")

    detail = informasi[hasil_prediksi]

    st.markdown(f"### {detail['nama']}")

    st.write(detail["deskripsi"])

    st.markdown("**Saran penanganan:**")

    for saran in detail["solusi"]:
        st.markdown(f"- {saran}")

    st.info(
        "Informasi dan saran penanganan ini merupakan panduan "
        "awal. Hasil prediksi model bukan diagnosis pasti, "
        "sehingga kondisi tanaman tetap perlu diperiksa "
        "secara langsung."
    )
```

# ==========================================

# FOOTER

# ==========================================

st.divider()

st.markdown(
"\<center>© 2026 | Klasifikasi Penyakit Tanaman Tomat "
"menggunakan MobileNetV2\</center>",
unsafe_allow_html=True
)
