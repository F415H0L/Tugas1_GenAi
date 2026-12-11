# Menjalankan dan menerapkan aplikasi

Jalankan perintah dari folder `Tugas1_GenAi` menggunakan virtual environment proyek:

```powershell
& ".\.venv\Scripts\python.exe" -m pip install -r ".\Module_18\requirements.txt"
& ".\.venv\Scripts\python.exe" -m streamlit run ".\Module_18\18.2\1.Chat App.py"
```

Pilih aplikasi lain dengan mengganti argumen file, misalnya:

```powershell
& ".\.venv\Scripts\python.exe" -m streamlit run ".\Module_18\18.3\1.RAG Chat App.py"
& ".\.venv\Scripts\python.exe" -m streamlit run ".\Module_18\18.4\app.py"
& ".\.venv\Scripts\python.exe" -m streamlit run ".\Module_18\18.5\1.Performance Patterns.py"
```

Atur `SUMOPOD_API_KEY`, `SUMOPOD_BASE_URL`, `SUMOPOD_LLM_MODEL`, dan
`SUMOPOD_EMBED_MODEL` dalam `Tugas1_GenAi/.env` atau environment. Jangan commit
file `.env` maupun `.streamlit/secrets.toml`.

Untuk Streamlit Community Cloud, unggah aplikasi ke repositori yang dapat diakses
oleh Cloud, pilih file aplikasi sebagai entry point, tambahkan variabel yang sama
di bagian Secrets, lalu deploy. Penyimpanan dalam session state dan indeks RAG
contoh ini bersifat sementara; gunakan database/vector store terkelola untuk
penyimpanan lintas sesi atau deployment.
