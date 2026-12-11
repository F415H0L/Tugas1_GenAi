from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
import sys

import streamlit as st

MODULE_ROOT = Path(__file__).resolve().parents[2]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from streamlit_common import create_client

st.set_page_config(page_title="Image Q&A", page_icon="🖼️")
st.title("Tanya Jawab Gambar")
st.caption("Unggah gambar lalu ajukan pertanyaan tentang isinya.")


@st.cache_resource
def get_model():
    return create_client()


image = st.file_uploader(
    "Pilih PNG atau JPEG",
    type=["png", "jpg", "jpeg"],
)
question = st.text_input("Pertanyaan tentang gambar")
if image:
    st.image(image)

if st.button("Tanyakan", disabled=image is None or not question.strip()):
    mime_type = mimetypes.guess_type(image.name)[0]
    if mime_type not in {"image/png", "image/jpeg"}:
        st.error("Format gambar tidak didukung.")
    else:
        encoded_image = base64.b64encode(image.getvalue()).decode("ascii")
        data_url = f"data:{mime_type};base64,{encoded_image}"
        try:
            client, model = get_model()
            stream = client.chat.completions.create(
                model=model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }],
                max_tokens=1024,
                stream=True,
            )

            def answer_tokens():
                for event in stream:
                    if event.choices:
                        content = event.choices[0].delta.content
                        if isinstance(content, str) and content:
                            yield content

            st.write_stream(answer_tokens())
        except Exception as exc:
            st.error(f"Gagal memproses gambar: {exc}")
