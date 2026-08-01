from distro import name
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

persist_directory = 'vector_store/chroma_db'

# query = input("Enter your query: ")
query = "Is it normal to find parts of AI challenging?"

model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma(
    persist_directory=persist_directory,
    embedding_function=model,
    collection_metadata={"hnsw:space": "cosine"}
    )

retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.5}
    )

relevant_docs = retriever.invoke(query)

llm_request = f"""
based on the following documents, answer the question below.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

documents:
{chr(10).join(f"- {doc.page_content}" for doc in relevant_docs)}
question:
{query}
"""

message = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": llm_request}
]

llm_model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.2,
    max_tokens=500,
    api_key=GROQ_API_KEY
)

result = llm_model.invoke(message)
print(result.content)