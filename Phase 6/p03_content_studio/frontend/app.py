"""Streamlit frontend for Project 03 - Multi-Agent Content Studio."""

import json
import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

DEFAULT_BACKEND_URL = os.getenv("CONTENT_BACKEND_URL", "http://127.0.0.1:8002").rstrip("/")
STAGES = ["Researcher", "Writer", "Editor", "SEO Specialist"]


def _model_options() -> list[str]:
    opts: list[str] = []
    if os.getenv("SUMOPOD_API_KEY"):
        opts.append(os.getenv("SUMOPOD_LLM_MODEL", "deepseek-v4-flash"))
    opts.extend(["gpt-4o", "gpt-4o-mini", "anthropic/claude-sonnet-4-5"])
    return list(dict.fromkeys(opts))

st.set_page_config(
    page_title="Multi-Agent Content Studio",
    page_icon="✍️",
    layout="wide",
)

if "backend_url" not in st.session_state:
    st.session_state.backend_url = DEFAULT_BACKEND_URL
if "latest_article" not in st.session_state:
    st.session_state.latest_article = ""
if "latest_topic" not in st.session_state:
    st.session_state.latest_topic = "article"

with st.sidebar:
    st.title("✍️ Content Brief")
    st.text_input("Backend URL", key="backend_url")
    backend_url = st.session_state.backend_url.strip().rstrip("/")
    topic = st.text_input(
        "Topic",
        value="Building Production RAG Systems with Python",
    )
    audience = st.text_input(
        "Target Audience",
        value="Python Developers & AI Engineers",
    )
    tone = st.selectbox(
        "Tone",
        options=[
            "Informative, practical, and clear",
            "Executive briefing",
            "Tutorial step-by-step",
            "Technical deep-dive",
        ],
    )
    target_words = st.slider("Target Word Count", min_value=400, max_value=2500, value=900, step=100)
    seo_keyword = st.text_input("Primary SEO Keyword", value="production RAG")
    model = st.selectbox(
        "LLM Model",
        options=_model_options(),
        index=0,
    )
    generate_clicked = st.button("Generate Article", type="primary", use_container_width=True)

st.title("Multi-Agent Content Studio")
st.caption(
    f"4-agent CrewAI pipeline (Researcher -> Writer -> Editor -> SEO Specialist) | `{backend_url}`"
)

if generate_clicked:
    if not topic.strip():
        st.warning("Please enter a topic in the sidebar.")
    else:
        try:
            create_resp = requests.post(
                f"{backend_url}/jobs",
                json={
                    "topic": topic,
                    "audience": audience,
                    "tone": tone,
                    "target_words": target_words,
                    "seo_keyword": seo_keyword,
                    "model": model,
                },
                timeout=10,
            )
            create_resp.raise_for_status()
            job_id = create_resp.json()["job_id"]

            progress_bar = st.progress(0, text="Starting pipeline...")
            stage_cols = st.columns(len(STAGES))
            stage_placeholders = [col.empty() for col in stage_cols]

            final_data: dict = {}
            with requests.get(
                f"{backend_url}/jobs/{job_id}/stream",
                stream=True,
                timeout=300,
            ) as stream_resp:
                stream_resp.raise_for_status()
                for raw_line in stream_resp.iter_lines(decode_unicode=True):
                    if not raw_line or not raw_line.startswith("data:"):
                        continue
                    data = json.loads(raw_line.split(":", 1)[1].strip())
                    progress_bar.progress(
                        int(data.get("progress", 0)),
                        text=f"Stage: {data.get('current_step', '')} ({data.get('progress', 0)}%)",
                    )
                    completed = set(data.get("completed_steps", []))
                    current = data.get("current_step", "")
                    for idx, stage in enumerate(STAGES):
                        if stage in completed:
                            stage_placeholders[idx].success(f"✅ {stage}")
                        elif stage == current:
                            stage_placeholders[idx].info(f"⏳ {stage}")
                        else:
                            stage_placeholders[idx].caption(f"• {stage}")

                    if data.get("status") in ("completed", "failed"):
                        final_data = data
                        break

            if final_data.get("status") == "completed":
                st.session_state.latest_article = final_data.get("result") or ""
                st.session_state.latest_topic = topic
                st.success("Article generated!")
            else:
                st.error(f"Job failed: {final_data.get('error', 'Unknown error')}")
        except requests.RequestException as exc:
            st.error(f"Could not connect to backend at `{backend_url}`: {exc}")

if st.session_state.latest_article:
    safe_slug = "_".join(st.session_state.latest_topic.lower().split())[:40] or "article"
    st.download_button(
        label="Download Markdown (.md)",
        data=st.session_state.latest_article,
        file_name=f"{safe_slug}.md",
        mime="text/markdown",
    )
    st.divider()
    st.markdown(st.session_state.latest_article)
else:
    st.info("Configure your Content Brief in the sidebar and click **Generate Article**.")
