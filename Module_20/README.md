# Module 20 — Evaluation & Observability

Implementasi orisinal mencakup structured JSON logging, trace/span berhierarki,
LLM-as-judge untuk faithfulness/relevance/hallucination/conciseness,
perbandingan regression baseline, dashboard Streamlit, dan production checklist.

## Isi dan menjalankan

Jalankan perintah dari folder `Tugas1_GenAi`:

```powershell
& ".\.venv\Scripts\python.exe" -m pip install -r ".\Module_20\requirements.txt"
& ".\.venv\Scripts\python.exe" ".\Module_20\20.1\1.Structured Logging and Tracing.py"
```

Untuk evaluasi model, set `SUMOPOD_API_KEY` pada `.env` root, lalu jalankan:

```powershell
& ".\.venv\Scripts\python.exe" ".\Module_20\20.2\1.LLM Judge Evaluation.py"
& ".\.venv\Scripts\python.exe" ".\Module_20\20.3\1.Regression Check.py"
& ".\.venv\Scripts\python.exe" -m streamlit run ".\Module_20\20.4\1.Observability Dashboard.py"
```

Evaluator memakai contoh lokal dari `20.2/evaluation_cases.jsonl` dan menulis
hasil JSONL ke `Module_20/evaluations.jsonl`. Path output dapat diubah dengan
`MODULE20_EVALUATIONS`. Baseline demo ada di `20.3/baseline.json`. Semua output
dan prompt perlu ditinjau sebelum menyimpan data sensitif dalam produksi.

## Pengujian

```powershell
& ".\.venv\Scripts\python.exe" -m unittest discover -s ".\Module_20\tests"
```
