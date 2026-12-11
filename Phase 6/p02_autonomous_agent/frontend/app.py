"""Streamlit frontend for Project 02 - Autonomous AI Agent."""

import json
import os
import uuid

import requests
import streamlit as st

DEFAULT_BACKEND_URL = os.getenv("AGENT_BACKEND_URL", "http://127.0.0.1:8001").rstrip("/")

st.set_page_config(
    page_title="Autonomous AI Agent",
    page_icon="🤖",
    layout="wide",
)

if "backend_url" not in st.session_state:
    st.session_state.backend_url = DEFAULT_BACKEND_URL
if "session_id" not in st.session_state:
    st.session_state.session_id = f"session-{uuid.uuid4().hex[:8]}"
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

with st.sidebar:
    st.title("🤖 Agent Controls")
    st.text_input("Backend URL", key="backend_url")
    backend_url = st.session_state.backend_url.strip().rstrip("/")
    st.text_input("Session ID", key="session_id")
    if st.button("New Session", use_container_width=True):
        st.session_state.session_id = f"session-{uuid.uuid4().hex[:8]}"
        st.session_state.chat_history = []
        st.rerun()

    st.subheader("Example Tasks")
    examples = [
        "Calculate the compound interest on $10,000 at 6.5% annually for 8 years using Python.",
        "What is the current time in Asia/Jakarta and UTC?",
        "Search best practices for RAG and save a short summary note for me.",
    ]
    for idx, ex in enumerate(examples):
        if st.button(ex[:52] + "...", key=f"ex_{idx}", use_container_width=True):
            st.session_state.pending_prompt = ex

    st.subheader("Session Notes")
    if st.button("Refresh Notes", use_container_width=True):
        pass
    try:
        resp = requests.get(
            f"{backend_url}/agent/sessions/{st.session_state.session_id}/notes",
            timeout=5,
        )
        if resp.ok:
            notes = resp.json().get("notes", [])
            if not notes:
                st.caption("No notes saved in this session yet.")
            for note in notes:
                with st.expander(note["title"]):
                    st.write(note["content"])
                    st.caption(note.get("created_at", ""))
    except requests.RequestException:
        st.caption("Start the FastAPI backend to view session notes.")

st.title("Autonomous AI Agent")
st.caption(f"Connected to `{backend_url}` | Thread: `{st.session_state.session_id}`")

for item in st.session_state.chat_history:
    with st.chat_message(item["role"]):
        if item.get("steps"):
            with st.expander(f"Agent steps ({len(item['steps'])})", expanded=False):
                for step in item["steps"]:
                    st.markdown(step)
        st.markdown(item["content"])

typed_prompt = st.chat_input("Give the agent a task...")
prompt = typed_prompt or st.session_state.pending_prompt
st.session_state.pending_prompt = None

if prompt:
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        steps: list[str] = []
        status_box = st.status("Running autonomous agent...", expanded=True)
        final_answer = ""

        try:
            with requests.post(
                f"{backend_url}/agent/query/stream",
                json={"message": prompt, "session_id": st.session_state.session_id},
                stream=True,
                timeout=120,
            ) as response:
                response.raise_for_status()
                event_name = "message"
                for raw_line in response.iter_lines(decode_unicode=True):
                    if raw_line is None or raw_line == "":
                        continue
                    if raw_line.startswith("event:"):
                        event_name = raw_line.split(":", 1)[1].strip()
                    elif raw_line.startswith("data:"):
                        payload = json.loads(raw_line.split(":", 1)[1].strip())
                        if event_name == "tool_call":
                            msg = f"🔧 **Tool:** `{payload['name']}` `{payload['input']}`"
                            steps.append(msg)
                            status_box.markdown(msg)
                        elif event_name == "tool_result":
                            msg = f"📤 **Result:** `{payload['output'][:300]}`"
                            steps.append(msg)
                            status_box.markdown(msg)
                        elif event_name == "thinking":
                            steps.append(f"💭 {payload['text']}")
                        elif event_name == "done":
                            final_answer = payload.get("answer", "")
                        elif event_name == "error":
                            final_answer = f"Agent error: {payload.get('detail')}"
            status_box.update(label="Completed", state="complete", expanded=False)
        except requests.RequestException as exc:
            status_box.update(label="Backend connection error", state="error", expanded=False)
            final_answer = f"Could not connect to backend at `{backend_url}`: {exc}"

        st.markdown(final_answer or "(No final answer returned)")
        st.session_state.chat_history.append(
            {"role": "assistant", "content": final_answer, "steps": steps}
        )
