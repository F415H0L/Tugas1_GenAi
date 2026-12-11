# 19.10 Latihan Modul 19

Contoh source code latihan 1 tersedia pada `1.py`; endpoint yang aktif pada
aplikasi utama berada di `19.5/chat.py`. Keduanya menerima 1-100 teks dan
mengembalikan array embedding sebagai float. Contoh penggunaan latihan 2 ada
di `2.py`; implementasi penyimpanan SQLite yang dipakai aplikasi ada di
`Module_19/conversation_store.py`. Tesnya ada di `Module_19/tests`:

1. `POST /v1/embed` menerima 1-100 teks dan mengembalikan embedding.
2. Chat dan RAG menyimpan pasangan pesan ketika `session_id` dikirim.
   `GET /v1/sessions/{session_id}` mengambil riwayat dari SQLite.
3. `GET /metrics` menampilkan metrik request, latency, dokumen, chunk, dan token
   dalam format eksposisi Prometheus.
4. Tes streaming memeriksa format SSE, event `done`, dan jumlah token keluaran.

Jalankan server dan tes dari folder `Tugas1_GenAi` mengikuti instruksi di
`Module_19/19.9/README.md`.
