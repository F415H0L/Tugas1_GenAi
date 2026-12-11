# Module 20 — Evaluation & Observability

Implementasi orisinal mencakup structured JSON logging, trace/span berhierarki,
LLM-as-judge untuk faithfulness/relevance/hallucination/conciseness,
perbandingan regression baseline, dashboard Streamlit, dan production checklist.

## Isi dan menjalankan

Jalankan perintah dari folder `Tugas1_GenAi`:

```powershell
& ".\.venv\Scripts\python.exe" -m pip install -r ".\Module_20\requirements.txt"
& ".\.venv\Scripts\python.exe" ".\Module_20\20.2\1.Structured Logging and Tracing.py"
& ".\.venv\Scripts\python.exe" ".\Module_20\20.3\1. Request Tracing.py"
```

The GenAI backend also enables JSON request logging and tracing automatically.
Set `LOG_LEVEL` to change the log verbosity; request events include a request ID,
HTTP method, path, status, latency, and trace/span IDs.

Untuk evaluasi model, set `SUMOPOD_API_KEY` pada `.env` root, lalu jalankan:

```powershell
& ".\.venv\Scripts\python.exe" ".\Module_20\20.4\1. LLM-as-Judge Evaluation.py"
```

Evaluator memakai contoh lokal dari `20.3/evaluation_cases.jsonl` dan menulis
hasil JSONL ke `Module_20/evaluations.jsonl`. Path output dapat diubah dengan
`MODULE20_EVALUATIONS`. Baseline contoh ada di `20.4/baseline.json`. Semua output
dan prompt perlu ditinjau sebelum menyimpan data sensitif dalam produksi.
Regression helpers ada di `20.5/1. Automated Regression Testing.py`; pemanggil
memberikan fungsi pipeline dan test case untuk menjalankan regression check.

## Metrics dashboard

Jalankan backend Module 19 yang menyediakan endpoint `/metrics`, lalu buka
dashboard dari folder `Tugas1`:

```powershell
& ".\.venv\Scripts\python.exe" -m streamlit run ".\Tugas1_GenAi\Module_20\20.6\1. Metrics Dashboard.py"
```

Dashboard membaca `http://127.0.0.1:8000/metrics` secara default. Ubah
`MODULE19_METRICS_URL` jika backend memakai alamat lain. Hasil evaluasi dari
`Module_20/evaluations.jsonl` ditampilkan bila file tersedia; lokasinya dapat
diubah dengan `MODULE20_EVALUATIONS`.

## Production checklist

Cetak 21 butir checklist untuk ditinjau sebelum deployment (dari folder
`Tugas1`):

```powershell
& ".\.venv\Scripts\python.exe" ".\Tugas1_GenAi\Module_20\20.7\1. Production Checklist.py"
```

Script ini menampilkan butir pemeriksaan; verifikasi tiap butir tetap dilakukan
oleh tim sebelum deployment.

## Pengujian

```powershell
& ".\.venv\Scripts\python.exe" -m unittest discover -s ".\Module_20\tests"
```
