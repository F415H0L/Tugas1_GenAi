# 19.3 Core Application

`main.py` membuat FastAPI app, menginisialisasi resource di lifespan, memasang
CORS dan middleware request timing, menangani exception yang tidak terduga,
serta mendaftarkan router chat, RAG, dan ops.

Konfigurasi `SUMOPOD_API_KEY` atau `OPENAI_API_KEY` mengaktifkan client OpenAI
compatible; `ANTHROPIC_API_KEY` menginisialisasi client Anthropic. Client
ditutup saat shutdown. Entry point lama `19.1/app.py` meneruskan ke app ini.
