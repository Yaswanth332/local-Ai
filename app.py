import os
import sys
import re
import threading

import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

from voice_input import record_audio
from speech_to_text import transcribe_audio
from browser_agent import handle_browser_command
from semantic_memory import maybe_extract_memory, search_memories
from memory import (
    load_memory,
    save_memory,
    load_history,
    add_history,
    search_memory,
)

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

memory = load_memory()

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------

st.set_page_config(
    page_title="Local AI Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Local AI Assistant")

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------

with st.sidebar:
    st.header("System")
    st.write("Model: qwen3:8b")

    st.header("Voice")
    tts_enabled = st.toggle("🔊 Speak responses", value=False)
    # Lazy import — only load pygame/edge-tts if TTS is on
    if tts_enabled:
        from text_to_speech import speak

    st.header("Memory")
    st.json(memory.get("user_profile", {}))
    st.subheader("Stats")
    st.write("Facts:", len(memory.get("important_facts", [])))
    st.write("History:", len(load_history()))

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------------
# Model loading (cached)
# ------------------------------------------------------------------

@st.cache_resource
def load_models():
    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    db = Chroma(
        persist_directory="db",
        embedding_function=embedding
    )
    llm = ChatOllama(model="qwen3:8b")
    return db, llm


db, llm = load_models()

# ------------------------------------------------------------------
# TTS helpers
# ------------------------------------------------------------------

def speak_async(text: str):
    """Fire-and-forget TTS in a background thread."""
    if not tts_enabled:
        return
    def _run():
        try:
            speak(text)
        except Exception as e:
            print(f"TTS error: {e}")
    threading.Thread(target=_run, daemon=True).start()


def stream_with_tts(prompt: str, placeholder) -> str:
    """Stream LLM tokens; speak each sentence as it completes."""
    full_text = ""
    buffer = ""
    sentence_end = re.compile(r'([.!?])\s')

    for chunk in llm.stream(prompt):
        token = chunk.content
        full_text += token
        buffer += token
        placeholder.markdown(full_text + "▌")

        match = sentence_end.search(buffer)
        if match:
            sentence = buffer[:match.end()].strip()
            buffer = buffer[match.end():]
            speak_async(sentence)

    if buffer.strip():
        speak_async(buffer.strip())

    placeholder.markdown(full_text)
    return full_text

# ------------------------------------------------------------------
# Chat history
# ------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ------------------------------------------------------------------
# Input row
# ------------------------------------------------------------------

col_text, col_mic = st.columns([8, 1])
with col_text:
    typed_question = st.chat_input("Ask anything, or say 'open gmail', 'search youtube for...'")
with col_mic:
    mic_clicked = st.button("🎤", help="Speak a command")

question = None
if typed_question:
    question = typed_question
elif mic_clicked:
    with st.spinner("Listening..."):
        audio_file = record_audio()
        question = transcribe_audio(audio_file)
    st.toast(f"You said: {question}")

# ------------------------------------------------------------------
# Process question
# ------------------------------------------------------------------

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    text = question.strip()
    lower = text.lower()

    # 1. Browser commands — no LLM needed
    browser_result = handle_browser_command(text)
    if browser_result:
        st.session_state.messages.append(
            {"role": "assistant", "content": browser_result}
        )
        with st.chat_message("assistant"):
            st.markdown(f"🌐 {browser_result}")
        speak_async(browser_result)
        add_history(text, browser_result)
        st.stop()

    # 2. Profile shortcut — remember name etc.
    if "my name is" in lower:
        name = text.split("my name is", 1)[-1].strip()
        memory["user_profile"]["name"] = name
        save_memory(memory)
        response = f"Nice to meet you, {name}! I'll remember your name."
        with st.chat_message("assistant"):
            st.markdown(response)
        st.session_state.messages.append({"role": "assistant", "content": response})
        speak_async(response)
        add_history(text, response)
        st.stop()

    # 3. Auto-extract semantic memory
    maybe_extract_memory(text)

    # 4. RAG retrieval
    retriever = db.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 8, "fetch_k": 20}
    )
    docs = retriever.invoke(text)
    doc_context = "\n\n".join(d.page_content for d in docs) or "None"

    # 5. Memory context (keyword + semantic)
    keyword_mems = search_memory(text)
    semantic_mems = search_memories(text, k=5)
    semantic_context = "\n".join(m["text"] for m in semantic_mems)
    combined_memory = "\n".join(
        keyword_mems + ([semantic_context] if semantic_context else [])
    ) or "None"

    # 6. Profile context
    profile = memory.get("user_profile", {})
    profile_context = "\n".join(f"{k}: {v}" for k, v in profile.items()) or "None"

    prompt = f"""You are a personal AI assistant.

User Profile:
{profile_context}

Relevant Memories:
{combined_memory}

Document Context:
{doc_context}

Question:
{text}

Answer clearly and concisely."""

    # 7. Stream response + TTS
    with st.chat_message("assistant"):
        placeholder = st.empty()
        answer = stream_with_tts(prompt, placeholder)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    add_history(text, answer)

    # 8. Sources expander
    if docs:
        with st.expander("📄 Sources"):
            for doc in docs:
                source = doc.metadata.get("source", "Unknown")
                st.write(f"**{source}**")
                st.write(doc.page_content[:300])
                st.divider()
