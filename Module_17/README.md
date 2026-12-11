# Module 17: Memory and State

This module contains independent, runnable examples for common conversation-memory
patterns and four exercises. The code implements the same concepts in an original
form; it is not a verbatim copy of the guide.

## Contents

- `17.1`: bounded recent-turn memory.
- `17.2`: rolling LLM-generated conversation summaries.
- `17.3`: JSON-based entity and fact extraction.
- `17.4`: persistent, session-isolated SQLite history.
- `17.5`: semantic memory backed by ChromaDB.
- `17.6`: a requirements-based memory strategy selector.
- `17.7/exercise`: hybrid memory, entity-aware chat, semantic SQLite search, and
  multi-user session management.

Examples that call a model read `SUMOPOD_API_KEY` from the environment or
`Tugas1_GenAi/.env`. Optional settings are `SUMOPOD_BASE_URL`,
`SUMOPOD_LLM_MODEL`, and `SUMOPOD_EMBED_MODEL`. Never put credentials in source
files. Vector examples require ChromaDB; model-backed examples require `openai`
and `python-dotenv`.

Run scripts from the project root using its Python environment. For example:

```powershell
& ".\.venv\Scripts\python.exe" ".\Tugas1_GenAi\Module_17\17.1\1.Window Memory.py"
& ".\.venv\Scripts\python.exe" ".\Tugas1_GenAi\Module_17\17.4\1.Persistent Session.py"
& ".\.venv\Scripts\python.exe" ".\Tugas1_GenAi\Module_17\17.6\1.Memory Strategy Selector.py" --semantic-recall
```

The SQLite examples create their database in the current working directory unless
an explicit `--db` path is provided. Vector examples use `./memory_chroma_db`.
