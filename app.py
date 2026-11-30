import os
import re
import html
import streamlit as st
from dotenv import load_dotenv
from pipeline import connect_database, load_embedding_model
from agents import run_agents

st.set_page_config(
    page_title="Asterline AI Assistant",
    page_icon="💬",
    layout="centered",
)

# --- WhatsApp-style CSS ---
st.markdown(
    """
    <style>
    .block-container {
        max-width: 720px;
        padding-top: 2rem;
        padding-bottom: 5rem;
    }
    .chat-header {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 10px 16px;
        background: #075e54;
        color: white;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    .chat-header h3 {
        margin: 0;
        font-size: 18px;
        color: white;
    }
    .chat-header p {
        margin: 0;
        font-size: 12px;
        color: #d1fae5;
    }
    .user-msg-container {
        display: flex;
        justify-content: flex-end;
        margin-bottom: 12px;
    }
    .user-msg-bubble {
        background-color: #d9fdd3;
        color: #111b21;
        padding: 10px 14px;
        border-radius: 12px 12px 2px 12px;
        max-width: 75%;
        box-shadow: 0 1px 1px rgba(0,0,0,0.12);
        font-size: 15px;
        line-height: 1.45;
        word-wrap: break-word;
    }
    .bot-msg-container {
        display: flex;
        justify-content: flex-start;
        margin-bottom: 12px;
    }
    .bot-msg-bubble {
        background-color: #ffffff;
        color: #111b21;
        padding: 10px 14px;
        border-radius: 12px 12px 12px 2px;
        max-width: 75%;
        box-shadow: 0 1px 1px rgba(0,0,0,0.12);
        border: 1px solid #e9edef;
        font-size: 15px;
        line-height: 1.45;
        word-wrap: break-word;
    }
    .sender-name {
        font-size: 11px;
        font-weight: 600;
        margin-bottom: 3px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_resources():
    """Load the embedding model and ChromaDB once, reused for all questions."""
    model = load_embedding_model()
    collection = connect_database()
    return model, collection


def get_api_key():
    """Get the latest API key dynamically from st.secrets or .env on every query."""
    api_key = ""
    # On Streamlit Cloud, st.secrets takes primary precedence
    try:
        if hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
            val = str(st.secrets["GEMINI_API_KEY"]).strip()
            if val:
                api_key = val
    except Exception:
        pass

    # Fallback to local .env file
    if not api_key:
        load_dotenv(override=True)
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if api_key:
        api_key = api_key.strip("'\" \r\n\t")
    return api_key


def clean_answer(text):
    """Strip out any raw source citations, chunk IDs, or document metadata from the bot reply."""
    if not text:
        return ""

    # Split and discard any metadata block starting with Chunk ID, Source, or Document Title
    split_patterns = [
        r"\n+\s*[\*\-]?\s*\**Chunk IDs?[\*\:]",
        r"\n+\s*[\*\-]?\s*\**Sources?[\*\:]",
        r"\n+\s*[\*\-]?\s*\**Document Titles?[\*\:]",
    ]
    cleaned = text
    for p in split_patterns:
        parts = re.split(p, cleaned, flags=re.IGNORECASE)
        if len(parts) > 1:
            cleaned = parts[0]

    # Filter out any lingering individual metadata lines
    lines = []
    for line in cleaned.splitlines():
        lower = line.lower().strip()
        if any(term in lower for term in ["chunk id", "chunk ids", "document title", "document titles", "source:"]):
            continue
        lines.append(line)

    return "\n".join(lines).strip()


def format_text(text):
    """Convert bold markdown, currency symbols, and linebreaks to HTML safely."""
    safe = html.escape(text)
    safe = safe.replace("$", "&#36;")
    safe = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", safe)
    safe = safe.replace("\n", "<br>")
    return safe


def render_user_message(text):
    """Render user message bubble on the right side (green)."""
    st.markdown(
        f"""
        <div class="user-msg-container">
            <div class="user-msg-bubble">
                <div class="sender-name" style="text-align: right; color: #128c7e;">You</div>
                {format_text(text)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_bot_message(text):
    """Render bot message bubble on the opposite left side (white)."""
    st.markdown(
        f"""
        <div class="bot-msg-container">
            <div class="bot-msg-bubble">
                <div class="sender-name" style="color: #075e54;">Asterline Bot</div>
                {format_text(text)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- WhatsApp Header ---
st.markdown(
    """
    <div class="chat-header">
        <div style="font-size: 26px;">💬</div>
        <div>
            <h3>Asterline AI Assistant</h3>
            <p>🟢 Online • Ask questions about Asterline Labs</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

model, collection = load_resources()
api_key = get_api_key()

if not api_key or api_key == "your_api_key_here":
    st.error("⚠️ GEMINI_API_KEY is missing. Please add your real key to .env and restart.")
    st.stop()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display previous conversation messages
for entry in st.session_state.chat_history:
    render_user_message(entry["question"])
    render_bot_message(entry["answer"])

query = st.chat_input("Type a message...")

if query:
    clean_query = query.strip()
    if clean_query:
        # Show user message immediately on right
        render_user_message(clean_query)

        # Run multi-agent pipeline
        with st.spinner("Typing..."):
            api_key = get_api_key()
            result = run_agents(collection, model, api_key, clean_query)

        if result.get("answer"):
            final_answer = clean_answer(result["answer"])
        else:
            final_answer = result.get("error", "No answer could be found.")

        # Show bot message immediately on opposite left side
        render_bot_message(final_answer)

        # Save to session history
        st.session_state.chat_history.append({
            "question": clean_query,
            "answer": final_answer,
        })
