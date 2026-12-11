# Mengapa Streamlit untuk aplikasi AI?

Streamlit menyediakan widget chat, state sesi, streaming, unggah file, cache, dan
indikator progress langsung dari Python. Karena script dijalankan ulang pada
interaksi, simpan percakapan atau hasil yang perlu dipertahankan pada
`st.session_state`. Gunakan `st.cache_resource` untuk client atau koneksi yang
dipakai ulang, dan `st.cache_data` untuk hasil data yang dapat diserialisasi.

Contoh lain dalam modul ini memperlihatkan pola-pola tersebut pada aplikasi
chat dan RAG.
