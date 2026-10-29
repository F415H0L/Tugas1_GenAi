import os
import anthropic
from dotenv import load_dotenv

# Membaca isi file .env, termasuk API key jika tersedia di sana.
load_dotenv()

# Nama model yang digunakan untuk permintaan API dan perhitungan.
MODEL = "qwen/qwen3.8-max:free"
client = anthropic.Anthropic(
    api_key=os.environ["ANTHROPIC_API_KEY"],
    base_url="https://api.xkiro.com",
)

# Harga perkiraan untuk setiap model, dihitung per 1 juta token.

PRICING = {
    MODEL: {"input": 3.00, "output": 15.00},  
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},  
    "claude-opus-4-5": {"input": 15.00, "output": 75.00},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
}

# Batas jumlah token konteks untuk masing-masing model.

CONTEXT_LIMITS = {
    MODEL: 1_000_000,
    "claude-sonnet-4-5": 200_000,
    "claude-opus-4-5": 200_000,
    "gpt-4o": 128_000,
    "gpt-4o-mini": 128_000,
    "gemini-1.5-pro": 1_000_000,
}

# Menghitung perkiraan biaya berdasarkan jumlah token masuk dan keluar.
def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Menghitung perkiraan biaya dalam USD berdasarkan harga per 1 juta token."""
    # Hentikan dengan pesan error jika model tidak tercatat di daftar harga.
    if model not in PRICING:
        raise ValueError(f"Unknown model: {model}")
    # Ambil harga input dan output untuk model yang dipilih.
    p = PRICING[model]
    # Kalikan jumlah token dengan harganya, lalu bagi 1 juta karena harga per 1 juta token.
    return (input_tokens * p["input"] + output_tokens * p["output"]) / 1_000_000

# Memeriksa apakah jumlah token masih berada dalam batas konteks model.
def fits_in_context(model: str, token_count: int, reserve_for_output: int = 2048) -> bool:
    # Ambil batas konteks model; jika tidak tercatat, gunakan batas perkiraan 128.000.
    limit = CONTEXT_LIMITS.get(model, 128_000)
    # Sisakan sejumlah token untuk jawaban, lalu periksa apakah totalnya masih muat.
    return token_count + reserve_for_output <= limit

# Jalankan contoh di bawah ini hanya jika file dijalankan langsung.
if __name__ == "__main__":
    # Minta API memperkirakan jumlah token pada pesan yang akan dikirim.
    response = client.messages.count_tokens(
        # Model yang dipakai untuk menghitung token.
        model=MODEL,
        # Instruksi umum kepada model.
        system="You are a concise assistant.",
        # Pertanyaan pengguna yang tokennya akan dihitung.
        messages=[{"role": "user", "content": "jelaskan kenapa bumi itu bulatExplain the transformer architecture.jelaskan juga pakai bahasa indonesia dan juga bahsa jepang tolong.jelasakan dengan detail dan juga jelaskan rag atau apapun itu    "}],
    )
    # Tampilkan perkiraan jumlah token masukan.
    print(f"Estimated input tokens: {response.input_tokens}")

    # Hitung perkiraan biaya untuk 500 token masukan dan 300 token keluaran.
    cost = estimate_cost(MODEL, input_tokens=500, output_tokens=300)
    print(f"Estimated cost: ${cost:.6f}")
    print(f"Fits in {MODEL} (50k tokens):", fits_in_context(MODEL, 50_000))
