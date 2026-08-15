# Naive RAG Pipeline

A simple **Retrieval-Augmented Generation (RAG)** pipeline using LangChain.

![Naive RAG Pipeline](./images/naive-rag.png)

## How it works

1. User asks a question.
2. The question is converted into an embedding.
3. Relevant documents are retrieved from the vector database.
4. The retrieved context is given to the LLM.
5. The LLM generates the final answer.

## Components

* **Embedding Model:** `all-MiniLM-L6-v2`
* **Vector Database:** ChromaDB
* **Retriever:** LangChain Retriever
* **LLM:** Ollama or OpenAI
* **Framework:** LangChain


## Run

```bash
python rag_pipe.py
```

The default example uses:

```text
Question: Who is Avery Lancaster?
Model: phi3:latest
```

## Purpose

This project demonstrates the basic **Naive RAG pipeline**:

**Question → Retrieval → Context → LLM → Answer**
