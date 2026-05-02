import streamlit as st
from PIL import Image
import numpy as np
from sklearn.cluster import KMeans
from io import BytesIO

st.set_page_config(page_title="Image Compressor", layout="centered")
st.markdown("""
    <style>
    body {
        background-color: #edd2fc;
        font-family: 'Segoe UI', sans-serif;
        color: #333333;
    }

    h1, h2, h3 {
        color: #0d6efd;  /* Blue text for headings */
    }

    .stButton>button {
        background-color: #c4daff;
        color: white;
        font-size: 16px;
        padding: 10px 20px;
        border-radius: 8px;
    }

    .stSlider > div > div {
        color: #edd2fc;
    }
    </style>
""", unsafe_allow_html=True)


st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
        font-family: 'Segoe UI', sans-serif;
    }
    .stButton>button {
        background-color: #0d6efd;
        color: white;
        font-size: 16px;
        border-radius: 8px;
        padding: 10px 20px;
    }
    </style>
""", unsafe_allow_html=True)

st.title("Image Compressor Using K-Means algorithm and Format Retention")

uploaded_file = st.file_uploader("Upload your image (JPG, PNG, JPEG)", type=["jpg", "jpeg", "png"])

if uploaded_file:
    original_image = Image.open(uploaded_file).convert("RGB")
    original_format = Image.open(uploaded_file).format
    original_size = uploaded_file.getbuffer().nbytes
    st.image(original_image, caption="Original Image", use_column_width=True)

    width, height = original_image.size

    st.markdown("Adjust Compression Settings")

    resize_percent = st.slider("Resize Image", min_value=10, max_value=100, value=100, step=10)
    k_colors = st.slider("Number of Colors (Color Quality)", min_value=4, max_value=256, value=64, step=4)

    new_width = int(width * (resize_percent / 100))
    new_height = int(height * (resize_percent / 100))

    if st.button("Compress Image"):
        with st.spinner("Processing..."):

            resized_image = original_image.resize((new_width, new_height))
            img_np = np.array(resized_image).reshape(-1, 3)

            kmeans = KMeans(n_clusters=k_colors, n_init="auto")
            labels = kmeans.fit_predict(img_np)
            compressed_pixels = kmeans.cluster_centers_.astype("uint8")[labels]
            compressed_image = compressed_pixels.reshape((new_height, new_width, 3))

            result_image = Image.fromarray(compressed_image)
            buf = BytesIO()

            save_format = original_format if original_format in ["JPEG", "PNG"] else "PNG"
            result_image.save(buf, format=save_format, optimize=True)
            compressed_size = buf.getbuffer().nbytes

            st.image(result_image, caption="Compressed Image", use_column_width=True)
            st.success("✅ Compression Complete!")
            st.write(f"**Original Size:** {original_size / 1024:.2f} KB")
            st.write(f"**Compressed Size:** {compressed_size / 1024:.2f} KB")

            extension = save_format.lower()
            mime_type = f"image/{extension}"
            st.download_button(
                label=f"Download Compressed {save_format}",
                data=buf.getvalue(),
                file_name=f"smart_compressed_image.{extension}",
                mime=mime_type
            )
