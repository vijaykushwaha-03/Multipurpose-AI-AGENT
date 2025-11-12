import os
import sys
from pathlib import Path
import streamlit as st

# Add project root to sys.path to allow imports from ai_agent
ROOT_DIR = str(Path(__file__).resolve().parents[1])
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)

from ai_agent.config import get_api_config
from ai_agent.pipeline import ChatAgent

st.set_page_config(page_title="AI Agent", page_icon="🤖", layout="centered")

# Sidebar: settings
with st.sidebar:
    st.title("Settings")
    base_config = get_api_config() or {}

    provider = st.selectbox(
        "Provider",
        options=["auto", "openai", "google"],
        index=0 if not base_config.get("provider") else ["auto","openai","google"].index(base_config.get("provider","auto"))
    )
    model_name = st.text_input("Model name", value=base_config.get("model_name","gpt-4o-mini"))
    temperature = st.slider("Temperature", 0.0, 1.0, float(base_config.get("temperature",0.7)), 0.05)
   # st.caption("API key is read from .env or environment variables and is not shown here.")

# Initialize agent
effective_api_key = base_config.get("api_key") or os.getenv("API_KEY", "")
config_key = f"{provider}|{model_name}|{temperature}|{bool(effective_api_key)}"
if "agent" not in st.session_state or st.session_state.get("config_key") != config_key:
    if effective_api_key and model_name:
        p = None if provider=="auto" else provider
        st.session_state.agent = ChatAgent(effective_api_key, model_name, temperature, p)
        st.session_state.config_key = config_key
    else:
        st.session_state.agent = None

st.title("🤖 AI Agent")
st.write("Type below and press Send. Use sidebar to adjust settings.")

# Chat input
with st.form(key="chat_form", clear_on_submit=True):
    user_input = st.text_area("You", height=100, placeholder="Ask me anything...")
    submitted = st.form_submit_button("Send")

# Display chat
if st.session_state.agent:
    for role, content in st.session_state.agent.messages:
        st.chat_message("user" if role=="user" else "assistant").write(content)

# Handle new input
if submitted:
    cleaned = (user_input or "").strip()
    if not cleaned:
        st.warning("Please type something to send.")
    elif not st.session_state.agent:
        st.error("Missing API key or model name. Set API_KEY and MODEL_NAME in your .env file.")
    else:
        st.chat_message("user").write(cleaned)
        with st.spinner("Thinking..."):
            response = st.session_state.agent.send(cleaned)
        st.chat_message("assistant").write(response)
