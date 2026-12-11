# 18.4 Multipage App

Contoh ini menggunakan fitur `pages/` bawaan Streamlit. `components/chat.py`
menyediakan helper untuk merender pesan dan menyiapkan session state,
sedangkan `utils/clients.py` menyediakan client Sumopod yang di-cache sebagai
resource. Konfigurasi tema/server berada di `Tugas1_GenAi/.streamlit/config.toml`.

Jalankan dari folder `Tugas1_GenAi`:

```powershell
& ".\.venv\Scripts\python.exe" -m streamlit run ".\Module_18\18.4\app.py"
```

Client memakai variabel `SUMOPOD_API_KEY` dari `.env`; file secret lokal tidak
perlu dibuat atau di-commit.
