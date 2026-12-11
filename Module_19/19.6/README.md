# 19.6 RAG Endpoint

`rag.py` menyediakan dua alur retrieval:

- Index leksikal lokal melalui `POST /v1/rag/index`, lalu cari dengan
  `POST /v1/rag/query` tanpa field `collection_name`.
- Index batch ke ChromaDB melalui `POST /v1/rag/index/documents`, lalu query
  dengan `collection_name` untuk mengambil konteks dan menghasilkan jawaban.

Alur ChromaDB memerlukan client OpenAI-compatible untuk embeddings dan client
model untuk generasi. Atur `SUMOPOD_API_KEY` atau `OPENAI_API_KEY`; untuk
generasi langsung dengan Claude, atur juga `ANTHROPIC_API_KEY`. Field
`use_reranking` harus tetap `false`; reranking belum menjadi bagian contoh ini.
