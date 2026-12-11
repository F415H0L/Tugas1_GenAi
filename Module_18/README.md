# Module 18 — Building AI Apps with Streamlit

Contoh-contoh Python di modul ini merupakan implementasi orisinal untuk
mempraktikkan chat UI, state sesi, streaming, unggah dokumen, pencarian RAG,
multipage app, caching, indikator progress, dan deployment.

## Isi modul

- `18.2`: chat streaming, pengaturan prompt, dan export percakapan JSON.
- `18.3`: RAG untuk file teks/Markdown, embeddings, retrieval, serta analitik sesi.
- `18.4`: aplikasi multipage dengan halaman chat dan tanya dokumen.
- `18.5`: Chroma vector-store resource cache, JSON data cache berdurasi satu jam,
  dan progress bar untuk indexing dokumen. `benchmark_sample.json` bisa dipakai
  langsung untuk mencoba data cache.
- `18.6`: petunjuk instalasi dan deployment.
- `18.7/exercise`: perbandingan dua model, export chat, image Q&A, dan analitik RAG.
- `tests`: pengujian fungsi chunking, retrieval, export, dan analytics tanpa panggilan API.

## Persiapan

Jalankan perintah dari folder `Tugas1_GenAi`:

```powershell
& ".\.venv\Scripts\python.exe" -m pip install -r ".\Module_18\requirements.txt"
```

Atur `SUMOPOD_API_KEY` dalam `Tugas1_GenAi/.env` atau environment variable.
Konfigurasi opsional: `SUMOPOD_BASE_URL`, `SUMOPOD_LLM_MODEL`, dan
`SUMOPOD_EMBED_MODEL`. Kredensial tidak boleh dimasukkan ke source code.

## Menjalankan

```powershell
& ".\.venv\Scripts\python.exe" -m streamlit run ".\Module_18\18.2\1.Chat App.py"
& ".\.venv\Scripts\python.exe" -m streamlit run ".\Module_18\18.3\1.RAG Chat App.py"
& ".\.venv\Scripts\python.exe" -m streamlit run ".\Module_18\18.4\app.py"
& ".\.venv\Scripts\python.exe" -m streamlit run ".\Module_18\18.5\1.Performance Patterns.py"
```

Empat latihan dapat dijalankan dengan cara yang sama, menggunakan file di
`Module_18/18.7/exercise`. Image Q&A dan perbandingan model mensyaratkan dukungan
model/provider untuk input gambar dan kedua model yang dimasukkan pengguna.

## Pengujian

```powershell
& ".\.venv\Scripts\python.exe" -m unittest discover -s ".\Module_18\tests"
```
