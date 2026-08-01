# RAG Pipeline in Python

A lightweight Retrieval-Augmented Generation (RAG) project for answering questions from local PDF documents using LangChain, Chroma, Hugging Face embeddings, and Groq LLMs.

## Overview

This project demonstrates an end-to-end RAG workflow:

1. Load PDF documents from a local folder.
2. Split the text into chunks.
3. Generate embeddings with a sentence-transformers model.
4. Store the embeddings in a persistent Chroma vector database.
5. Retrieve the most relevant chunks for a user query.
6. Pass those retrieved passages to a Groq model to generate an answer.

## Project Structure

- [ingestion.py](ingestion.py) — loads PDFs, splits the text into chunks, and builds the vector store.
- [retrieval.py](retrieval.py) — loads the saved Chroma index, retrieves relevant documents, and invokes the LLM.
- [data](data) — source PDF documents used for indexing.
- [vector_store](vector_store) — persistent Chroma vector database directory.

## Features

- PDF ingestion through `DirectoryLoader` and `PyPDFLoader`
- Recursive chunk splitting for better search granularity
- Semantic embeddings using `HuggingFaceEmbeddings`
- Persistent vector storage with Chroma
- MMR retrieval for more relevant document selection
- Answer generation via Groq's chat API

## Requirements

Install the required dependencies:

```bash
pip install langchain langchain-community langchain-huggingface langchain-chroma langchain-groq python-dotenv pypdf sentence-transformers
```

You will also need:

- a Groq API key
- PDF files placed in the [data](data) directory

## Environment Setup

Create a `.env` file in the project root:

```env
HF_TOKEN=your_hugging_face_token_here
GROQ_API_KEY=your_groq_api_key_here
```

## Run the Pipeline

### 1. Build the vector store

```bash
python ingestion.py
```

This script:

- reads all PDF files in the data folder
- splits them into chunks
- creates embeddings
- persists the vector store in [vector_store](vector_store)

### 2. Query the indexed documents

```bash
python retrieval.py
```

The current example uses a hardcoded query in [retrieval.py](retrieval.py). You can replace that value to test different questions against your stored documents.

## Example Flow

```text
PDF files in data/
    ↓
Ingestion pipeline
    ↓
Chunking + embedding generation
    ↓
Chroma vector store persistence
    ↓
Semantic retrieval
    ↓
LLM answer generation
```

## Notes

- The embedded model currently used is `sentence-transformers/all-MiniLM-L6-v2`.
- Retrieval uses the Chroma vector database with cosine similarity metadata.
- The current retrieval example is configured to use Groq's `llama-3.3-70b-versatile` model.

## Future Improvements

- Add a small CLI or web interface for live querying
- Support more file formats beyond PDFs
- Add evaluation or retrieval-quality metrics
- Replace the hardcoded query with user input
- Include a proper `requirements.txt` and packaging setup

