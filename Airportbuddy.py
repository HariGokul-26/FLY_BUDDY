import streamlit as st
import requests

# ============================ CONFIG ===================================
BACKEND_URL = "http://localhost:8000/query"
APP_NAME = " Fly Buddy"
APP_TAGLINE = "Your AI Assistant to guide you around the airport"
# =======================================================================

st.set_page_config(
    page_title=APP_NAME,
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------- Force dark mode ----------
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background-color: #0e1117;
        color: #fafafa;
    }
    [data-testid="stHeader"] {display: none;}
    [data-testid="stSidebar"] {display: none;}
    </style>
    """,
    unsafe_allow_html=True
)

# ---------- Custom CSS for Dark Theme ----------
st.markdown("""
    <style>
    .header {
        background: linear-gradient(90deg, #0d47a1, #00695c);
        padding: 1.5rem;
        border-radius: 10px;
        text-align: center;
        color: #ffffff;
        margin-bottom: 1rem;
        box-shadow: 0px 4px 12px rgba(0,0,0,0.6);
    }
    .header h1 {margin: 0; font-size: 2rem; font-weight: 700;}
    .header p {margin: 0; font-size: 1.1rem; opacity: 0.9;}

    # .chat-box {
    #     max-height: 65vh;
    #     overflow-y: auto;
    #     background: #1c1f26;
    #     border-radius: 12px;
    #     padding: 1rem;
    #     box-shadow: inset 0 0 10px rgba(0,0,0,0.8);
    # }

    .user-msg, .bot-msg {
        padding: 12px 16px;
        border-radius: 18px;
        margin: 8px 0;
        max-width: 75%;
        line-height: 1.4;
        word-wrap: break-word;
        box-shadow: 0px 2px 6px rgba(0,0,0,0.5);
        font-size: 0.95rem;
    }
    .user-msg {
        background: linear-gradient(135deg, #008080, #00b894);
        color: white;
        margin-left: auto;
        text-align: right;
    }
    .bot-msg {
        background: #2c3e50;
        color: #e0e0e0;
        margin-right: auto;
    }

    .user-icon, .bot-icon {
        width: 32px; height: 32px;
        border-radius: 50%;
        display: inline-block;
        text-align: center;
        line-height: 32px;
        font-size: 16px;
        font-weight: bold;
        margin: 0 8px;
    }
    .user-icon {background: #008080; color: white; float: right;}
    .bot-icon {background: #0d47a1; color: white; float: left;}

    .sources {
        font-size: 0.85rem;
        color: #aaa;
        margin: 4px 0 10px 36px;
        padding: 6px 10px;
        background: #212833;
        border-left: 3px solid #00b894;
        border-radius: 6px;
    }
    </style>
""", unsafe_allow_html=True)
# ---------- State init ----------
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": f"👋 Hey, I am {APP_NAME} — {APP_TAGLINE}. How can I assist you today?"}
    ]

# ---------- Header ----------
st.markdown(f"""
<div class="header">
    <h1>✈️ {APP_NAME}</h1>
    <p>{APP_TAGLINE}</p>
</div>
""", unsafe_allow_html=True)

# ---------- Chat history ----------
st.markdown('<div class="chat-box">', unsafe_allow_html=True)
for msg in st.session_state["messages"]:
    if msg["role"] == "user":
        st.markdown(f"""
        <div style="display:flex; align-items:center; justify-content:flex-end;">
            <div class="user-msg">{msg['content']}</div>
            <div class="user-icon">🧑</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
            <div style="display:flex; align-items:flex-start;">
                <div class="bot-icon">🤖</div>
                <div class="bot-msg">{msg['content']}</div>
            </div>
            """, unsafe_allow_html=True)
st.markdown('</div>', unsafe_allow_html=True)
# ---------- Input box + bot typing handling ----------
with st.form("chat_form", clear_on_submit=True):
    cols = st.columns([10, 1])
    user_input = cols[0].text_input("Type your message:", "", label_visibility="collapsed")
    submitted = cols[1].form_submit_button("➤")

    if submitted and user_input:
        # Step 1: Add user message immediately
        st.session_state["messages"].append({"role": "user", "content": user_input})

        # Step 2: Add temporary bot "typing..." placeholder in chat history
        placeholder_idx = len(st.session_state["messages"])
        st.session_state["messages"].append({"role": "assistant", "content": "💬 Bot is typing..."})

        # Store the index for later replacement
        st.session_state["last_placeholder_idx"] = placeholder_idx

        # Trigger rerun so UI updates with user + typing bubble
        st.rerun()

# ---------- Replace placeholder with backend answer ----------
if "last_placeholder_idx" in st.session_state:
    idx = st.session_state["last_placeholder_idx"]
    user_query = st.session_state["messages"][idx - 1]["content"]  # last user message

    try:
        resp = requests.post(BACKEND_URL, json={"query": user_query})
        if resp.status_code == 200:
            answer = resp.json().get("answer", "⚠️ Error: No answer returned")
        else:
            answer = f"⚠️ Backend error {resp.status_code}"
    except Exception as e:
        answer = f"⚠️ Could not connect to backend: {e}"

    # Replace typing placeholder with real bot response
    st.session_state["messages"][idx] = {"role": "assistant", "content": answer}

    # Remove tracking key
    del st.session_state["last_placeholder_idx"]

    # Rerun to show final answer
    st.rerun()

