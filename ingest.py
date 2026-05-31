import os
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

documents = []

folder = "data/documents"

for file in os.listdir(folder):

    path = os.path.join(folder, file)

    if file.endswith(".pdf"):

        pdf = PdfReader(path)

        text = ""

        for page in pdf.pages:
            text += page.extract_text() or ""

        documents.append(text)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = []

for doc in documents:
    chunks.extend(splitter.split_text(doc))

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma.from_texts(
    chunks,
    embedding,
    persist_directory="db"
)

print(f"Indexed {len(chunks)} chunks")