# Module 19 — FastAPI for GenAI Backends

Implementasi orisinal untuk backend GenAI: lifecycle async, validasi Pydantic,
CORS, request ID dan timing middleware, rate limiting, chat JSON/SSE, embeddings,
riwayat sesi SQLite, indexing serta retrieval dokumen sederhana, metrik Prometheus,
health check, dan pencatatan usage.

## Isi

- `19.1`: alasan memakai FastAPI; `app.py` tetap menjadi entry point kompatibilitas.
- `19.2`: gambaran struktur aplikasi.
- `19.3/main.py`: lifecycle aplikasi, CORS, middleware, dan pendaftaran router.
- `19.4/models.py`: model request/response dengan validasi Pydantic.
- `19.5/chat.py`: chat Anthropic/OpenAI-compatible, embeddings, autentikasi API
  key, dan streaming SSE.
- `19.6/rag.py`: retrieval leksikal lokal dan RAG berbasis ChromaDB.
- `19.7/background_tasks.py`: autentikasi API key, rate limiting, serta
  pencatatan interaksi dan penggunaan ke SQLite lewat background tasks.
- `19.8/ops_routes.py`: health, metrik Prometheus, dan riwayat sesi.
- `19.9`: instruksi menjalankan dan menguji API.
- `api_common.py`: index dokumen, model API, dan factory client provider.
- `conversation_store.py`: penyimpanan riwayat sesi di SQLite.
- `tests`: tes endpoint dan helper tanpa panggilan ke provider eksternal.
- `19.10/exercise`: ringkasan endpoint dan tes yang melengkapi latihan Modul 19.

## Instalasi dan menjalankan

Dari folder `Tugas1_GenAi`:

```powershell
& ".\.venv\Scripts\python.exe" -m pip install -r ".\Module_19\requirements.txt"
& ".\.venv\Scripts\python.exe" -m uvicorn app:app --app-dir ".\Module_19\19.1" --reload
```

Server berjalan di `http://127.0.0.1:8000`; dokumentasi interaktif ada di
`http://127.0.0.1:8000/docs`. Konfigurasikan `SUMOPOD_API_KEY` atau
`OPENAI_API_KEY` di `.env` root untuk mengaktifkan endpoint chat. `ANTHROPIC_API_KEY`
akan menginisialisasi client Anthropic saat startup untuk dipakai router yang
menggunakan provider tersebut. Pengaturan opsional:
`SUMOPOD_BASE_URL`, `SUMOPOD_LLM_MODEL`, `MODULE19_ALLOWED_ORIGINS`,
`ALLOWED_ORIGINS`, `MODULE19_RATE_LIMIT`, `MODULE19_USAGE_DB`, dan
`MODULE19_API_KEY`. API dapat dilindungi dengan daftar key `API_KEYS` (pisahkan
dengan koma) atau satu `MODULE19_API_KEY`; gunakan header `X-API-Key` atau
`Authorization: Bearer <key>`. Autentikasi nonaktif pada mode lokal jika key
tidak disetel, jadi selalu tetapkan untuk deployment.

Contoh mengindeks dan mencari satu dokumen di index leksikal lokal:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/rag/index `
  -ContentType "application/json" `
  -Body '{"doc_id":"panduan","text":"FastAPI mendukung endpoint asynchronous untuk backend AI."}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/rag/query `
  -ContentType "application/json" -Body '{"query":"endpoint asynchronous","limit":3}'
```

Index contoh ini in-memory dan akan kosong setelah server dimulai ulang. SSE
mengirim event `data: {"content":"..."}`, event `done` dengan jumlah token
keluaran dari provider (atau perkiraan berbasis kata jika provider tidak
mengirim usage), lalu `data: [DONE]`. Metrik Prometheus tersedia di `/metrics`,
termasuk `http_requests_total`, `http_request_duration_seconds`, dan
`llm_tokens_total`, serta ringkasan `uptime_seconds`, `requests_total`,
`requests_errored`, dan `tokens_total`. `/health` mengembalikan uptime, versi,
dan status provider yang terkonfigurasi; status menjadi `degraded` jika provider
belum dikonfigurasi atau pemeriksaan konektivitas gagal.
`POST /v1/rag/answer` menggunakan potongan retrieval sebagai konteks model dan
mengembalikan jawaban beserta sumbernya. Kirim `session_id` pada request chat
atau RAG untuk menyimpan pasangan pesan; riwayat dapat dibaca di
`GET /v1/sessions/{session_id}`. Database sesi memakai `MODULE19_CONVERSATION_DB`
atau default `conversations.sqlite3`.

Endpoint embedding menerima paling banyak 100 teks:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/v1/embed `
  -ContentType "application/json" -Body '{"texts":["teks pertama","teks kedua"]}'
```

Model embedding opsional dapat diatur dengan `SUMOPOD_EMBED_MODEL`.
Model chat pada request divalidasi terhadap `claude-sonnet-4-5`,
`claude-haiku-4-5`, `claude-opus-4-5`, `gpt-4o`, dan `gpt-4o-mini`.
`SUMOPOD_LLM_MODEL` dapat dipakai untuk mengganti model request.

Untuk index ChromaDB, kirim batch dokumen ke `POST /v1/rag/index/documents`,
lalu `POST /v1/rag/query` dengan `collection_name` dan `query` untuk mendapat
jawaban serta sumber. Jika `collection_name` tidak dikirim, `/v1/rag/query`
tetap menjalankan pencarian leksikal lokal.

## Pengujian

```powershell
& ".\.venv\Scripts\python.exe" -m unittest discover -s ".\Module_19\tests"
```
