import json, io
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import tensorflow as tf

BASE=Path(__file__).resolve().parent
st.set_page_config(page_title="GovShield AI Lite",page_icon="🛡️",layout="centered")
st.title("GovShield AI Lite")
st.caption("Pemeriksaan awal citra wajah Real vs Fake")
@st.cache_resource
def load_resources():
    return tf.keras.models.load_model(BASE/"model.keras",compile=False),json.loads((BASE/"metadata.json").read_text())
model,meta=load_resources()
st.info("Unggah satu gambar wajah. Hasil hanya indikasi model, bukan verifikasi identitas atau bukti penipuan.")
file=st.file_uploader("Pilih gambar",type=["jpg","jpeg","png","webp"])
if file:
    raw=file.getvalue()
    if len(raw)>10*1024*1024:
        st.error("Batas ukuran file 10 MB");st.stop()
    try:
        im=ImageOps.exif_transpose(Image.open(io.BytesIO(raw))).convert("RGB")
        st.image(im,caption="Gambar input",width=320)
        size=int(meta["image_size"])
        x=np.asarray(im.resize((size,size),Image.Resampling.BILINEAR),dtype=np.uint8)
        score=float(model.predict(x[None,...],verbose=0).ravel()[0]);threshold=float(meta["threshold"])
        st.subheader("FAKE | indikasi manipulatif/sintetis" if score>=threshold else "REAL | indikasi asli")
        st.metric("Skor kelas Fake (belum terkalibrasi)",f"{score:.1%}")
        st.progress(float(np.clip(score,0,1)))
        st.caption(f"Threshold keputusan: {threshold:.2f}")
        st.warning("Verifikasi sumber secara independen. Model belum tervalidasi untuk semua jenis deepfake.")
    except Exception as err:
        st.error("Gambar tidak berhasil diproses.")
st.caption("Gunakan gambar publik atau gambar yang Anda berhak memproses.")
