import os
import sys

# from langchain_community.document_loaders import (
#     PyPDFLoader,
#     TextLoader,
#     Docx2txtLoader,
#     CSVLoader
# )
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.vectorstores import Chroma
# from langchain_community.embeddings import HuggingFaceEmbeddings

# from langchain_ollama import ChatOllama
# from langchain.chains import RetrievalQA

# docs = []

# folder = "data/documents"

# for file in os.listdir(folder):

#     filepath = os.path.join(folder, file)

#     try:

#         if file.endswith(".pdf"):
#             docs.extend(PyPDFLoader(filepath).load())

#         elif file.endswith(".txt"):
#             docs.extend(TextLoader(filepath).load())

#         elif file.endswith(".docx"):
#             docs.extend(Docx2txtLoader(filepath).load())

#         elif file.endswith(".csv"):
#             docs.extend(CSVLoader(filepath).load())

#         print(f"Loaded: {file}")

#     except Exception as e:
#         print(f"Failed: {file}")
#         print(e)

# if not docs:
#     print("No documents found!")
#     exit()

# splitter = RecursiveCharacterTextSplitter(
#     chunk_size=500,
#     chunk_overlap=50
# )

# chunks = splitter.split_documents(docs)

# embeddings = HuggingFaceEmbeddings(
#     model_name="BAAI/bge-small-en-v1.5"
# )

# vectordb = Chroma.from_documents(
#     chunks,
#     embeddings,
#     persist_directory="chroma_db"
# )

# llm = ChatOllama(
#     model="qwen3:8b"
# )

# qa = RetrievalQA.from_chain_type(
#     llm=llm,
#     retriever=vectordb.as_retriever(
#         search_kwargs={"k": 5}
#     ),
#     return_source_documents=True
# )

# while True:

#     question = input("\nAsk: ").strip()

#     if not question:
#         continue

#     if question.lower() == "exit":
#         break

#     result = qa.invoke({"query": question})

#     print("\nAnswer:")
#     print(result["result"])

#     files = set()

#     for doc in result["source_documents"]:

#         source = doc.metadata.get("source")

#         if source:
#             files.add(os.path.basename(source))

#     print("\nFiles Used:")

#     for file in files:
#         print("-", file)



import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

from voice_input import record_audio
from speech_to_text import transcribe_audio
from memory import (
    load_memory,
    save_memory,
    load_history,
    add_history,
    search_memory
)

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

memory = load_memory()

# -----------------------
# Streamlit Page
# -----------------------

st.set_page_config(
    page_title="Local AI Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Local AI Assistant")

with st.sidebar:
    st.header("System")
    st.write("Model: qwen3:8b")
    st.write("Embedding:")
    st.write("all-MiniLM-L6-v1.5")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    st.header("Memory")
    st.json(memory.get("user_profile", {}))

    st.subheader("Stats")
    st.write("Facts:", len(memory.get("important_facts", [])))
    st.write("History:", len(load_history()))

# -----------------------
# Models
# -----------------------

@st.cache_resource
def load_models():

    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = Chroma(
        persist_directory="db",
        embedding_function=embedding
    )

    llm = ChatOllama(
        model="qwen3:8b"
    )

    return db, llm


db, llm = load_models()

# -----------------------
# Chat Memory
# -----------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# display previous messages

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -----------------------
# User Input
# -----------------------

question = None

typed_question = st.chat_input("Ask anything...")

if typed_question:
    question = typed_question

if st.button("🎤 Speak"):
    audio_file = record_audio()
    question = transcribe_audio(audio_file)

    st.success(f"You said: {question}")

if question:

    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    text = question.lower()
    if "my name is" in text:
        name = question.split("my name is", 1)[-1].strip()
        memory["user_profile"]["name"] = name
        save_memory(memory)
        response = f"Nice to meet you {name}. I will remember your name."
        add_history(question, response)
        with st.chat_message("assistant"):
            st.markdown(response)
        st.session_state.messages.append(
            {"role": "assistant", "content": response}
        )
    else:
        memory_results = search_memory(question)

        retriever = db.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 8,
                "fetch_k": 20
            }
        )

        docs = retriever.invoke(question)

        doc_context = "\n\n".join(
            [doc.page_content for doc in docs]
        ) or "None"

        memory_context = "\n".join(memory_results) or "None"

        profile = memory.get("user_profile", {})
        profile_context = "\n".join(
            [f"{k}: {v}" for k, v in profile.items()]
        ) or "None"

        prompt = f"""
You are a personal AI assistant.

User Profile:
{profile_context}

Relevant Memories:
{memory_context}

Document Context:
{doc_context}

Question:
{question}

Use memory when relevant.
Use documents when relevant.
If both exist, combine them.
"""

        response = llm.invoke(prompt)

        answer = response.content
        add_history(question, answer)

        with st.chat_message("assistant"):
            st.markdown(answer)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

        # -----------------------
        # Sources

        with st.expander("Sources"):
            for i, doc in enumerate(docs):

                source = doc.metadata.get("source", "Unknown")

                st.write(
                    f"📄 {source}"
                )

                st.write(
                    doc.page_content[:300]
                )

                st.divider()
