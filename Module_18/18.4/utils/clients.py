from pathlib import Path
import sys
from typing import Any

import streamlit as st

MODULE_ROOT = Path(__file__).resolve().parents[2]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from streamlit_common import create_client


@st.cache_resource
def get_sumopod_client() -> tuple[Any, str]:
    """Return the cached OpenAI-compatible Sumopod client and chat model."""
    return create_client()
