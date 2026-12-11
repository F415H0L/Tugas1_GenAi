from pathlib import Path
import sys

import streamlit as st

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

st.set_page_config(page_title="AI Apps", page_icon="🧭")
st.title("Contoh Aplikasi AI")
st.write(
    "Gunakan navigasi di samping untuk membuka halaman chat atau tanya dokumen. "
    "Setiap halaman menyimpan percakapannya pada session state."
)
st.info("Contoh ini menggunakan fitur pages bawaan Streamlit.")
