# 19.9 Menjalankan dan Menguji

Jalankan perintah dari folder `Tugas1_GenAi`:

```powershell
& ".\.venv\Scripts\python.exe" -m pip install -r ".\Module_19\requirements.txt"
& ".\.venv\Scripts\python.exe" -m uvicorn app:app --app-dir ".\Module_19\19.1" --reload
& ".\.venv\Scripts\python.exe" -m unittest discover -s ".\Module_19\tests" -v
```

Server berjalan di `http://127.0.0.1:8000`; OpenAPI UI tersedia di
`http://127.0.0.1:8000/docs`. Untuk mengaktifkan model, set `SUMOPOD_API_KEY`
di environment atau file `.env` root.

Untuk production, matikan `--reload` dan jalankan beberapa worker:

```powershell
& ".\.venv\Scripts\python.exe" -m uvicorn app:app --app-dir ".\Module_19\19.1" --host 0.0.0.0 --port 8000 --workers 4
```

Gunicorn hanya untuk Linux/macOS atau WSL, bukan Windows native:

```sh
gunicorn app:app --chdir ./Module_19/19.1 -w 4 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:8000
```

Tes contoh 19.9 dan seluruh tes API dapat dijalankan terpisah:

```powershell
& ".\.venv\Scripts\python.exe" ".\Module_19\19.9\1.Running and Testing.py"
& ".\.venv\Scripts\python.exe" -m unittest discover -s ".\Module_19\tests" -v
```

Tes autentikasi mengatur `MODULE19_API_KEY` sementara. Tanpa key yang
dikonfigurasi, autentikasi lokal pada aplikasi memang nonaktif.
