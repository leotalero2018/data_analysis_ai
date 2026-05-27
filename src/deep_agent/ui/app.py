import streamlit as st
from deep_agent.ui.auth import require_login
from deep_agent.ui.sidebar import render_sidebar
from deep_agent.ui.chat import render_chat


def main():
    st.set_page_config(page_title="Deep Agent Analyst", layout="wide")
    user = require_login()
    conv_id = render_sidebar(user)
    if conv_id is None:
        st.info("Click **New chat** in the sidebar to start.")
        return
    model_choice = st.session_state.get("model_choice", "openai:gpt-4o-mini")
    render_chat(conv_id, model_choice)


if __name__ == "__main__":
    main()
