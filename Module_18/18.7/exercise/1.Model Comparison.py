from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import time

import streamlit as st

MODULE_ROOT = Path(__file__).resolve().parents[2]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from streamlit_common import create_client

st.set_page_config(page_title="Perbandingan Model", page_icon="⚖️")
st.title("Perbandingan Model")
st.caption("Mengirim prompt ke dua model secara paralel.")


@st.cache_resource
def get_client_and_default_model():
    return create_client()


def request_answer(client, model: str, prompt: str) -> tuple[str, int, int, float]:
    started = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
    )
    if not response.choices:
        raise RuntimeError(f"Model {model} tidak mengembalikan jawaban.")
    content = response.choices[0].message.content or ""
    usage = response.usage
    input_tokens = getattr(usage, "prompt_tokens", 0) if usage else 0
    output_tokens = getattr(usage, "completion_tokens", 0) if usage else 0
    return content, input_tokens, output_tokens, time.perf_counter() - started


prompt = st.text_area("Prompt")
default_model = ""
try:
    _, default_model = get_client_and_default_model()
except Exception as exc:
    st.info(f"Model tersedia setelah konfigurasi API: {exc}")
model_a = st.text_input("Model A", value=default_model)
model_b = st.text_input("Model B", value=default_model)

if st.button("Bandingkan", disabled=not prompt.strip() or not model_a or not model_b):
    try:
        client, _ = get_client_and_default_model()

        async def run_both():
            return await asyncio.gather(
                asyncio.to_thread(request_answer, client, model_a, prompt),
                asyncio.to_thread(request_answer, client, model_b, prompt),
            )

        left, right = st.columns(2)
        results = asyncio.run(run_both())
        for column, model, result in zip(
            (left, right), (model_a, model_b), results
        ):
            content, input_tokens, output_tokens, latency = result
            column.subheader(model)
            column.write(content)
            column.caption(
                f"Latensi: {latency:.2f} dtk · Input: {input_tokens} token · "
                f"Output: {output_tokens} token"
            )
    except Exception as exc:
        st.error(f"Perbandingan gagal: {exc}")
