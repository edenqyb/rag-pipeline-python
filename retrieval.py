from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

persist_directory = 'vector_store/chroma_db'

query = input("Enter your query: ")

model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorestore = Chroma(
    persist_directory=persist_directory,
    embedding_function=model,
    collection_metadata={"hnsw:space": "cosine"}
    )

retriever = vectorestore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs=
        {
          "k": 5,
          "score_threshold": 0.3
        }
    )

relevant_docs = retriever.invoke(query)

for i, doc in enumerate(relevant_docs):
    print(f"Document {i+1}:")
    print(doc.page_content)
    print("\n---\n")