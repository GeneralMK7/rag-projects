import os
from pathlib import Path
import glob

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


DATA_DIR = "../knowledge_base"
DB_DIR = "./chroma_db"


def load_files():

    documents = []
    for files in glob.glob(f"{DATA_DIR}/**/*.md", recursive=True):
        with open(files, "r", encoding="utf-8") as f:
            content = f.read()
            documents.append(Document(page_content=content, metadata={"source": str(Path(files).relative_to(DATA_DIR))}))

    return documents



def load_store():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    if os.path.exists(DB_DIR):
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    docs = load_files()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=200)
    chunks = text_splitter.split_documents(docs)

    return Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)


def build_retriever():
    return load_store().as_retriever(search_kwargs={"k": 3})

