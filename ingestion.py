from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
import os, re

load_dotenv()

def ingest_pipeline():
    print("Starting ingestion pipeline...")

    documents = load_documents()
    chunks = split_documents(documents)
    vectorstore = vector_store(chunks)

def load_documents(data_path='data'):
    if not os.path.exists(data_path):
        raise ValueError("Data path does not exist")

    loader = DirectoryLoader(
        data_path,
        '*.pdf',
        loader_cls=PyPDFLoader
    )

    documents = loader.load()
    if len(documents) == 0:
        raise ValueError("No documents found in the specified path")

    return documents

def split_documents(documents, chunk_size=800, chunk_overlap=100):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)

    return chunks

def vector_store(chunks, persist_directory='vector_store/chroma_db'):
    model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space": "cosine"}
    )

    return vectorstore

if __name__ == "__main__":
    ingest_pipeline()

