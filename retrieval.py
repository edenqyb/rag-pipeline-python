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

llm_model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.2,
    max_tokens=500,
    api_key=GROQ_API_KEY
)

chat_history = []
MAX_HISTORY = 5

def answer_question(query, chat_history):
    if chat_history:
        history_text = "\n".join(
            f"{turn['role']}: {turn['content']}" for turn in chat_history
        )
        rewrite_messages = [
            {
                "role": "system",
                "content": (
                    "You rewrite follow-up questions into standalone, specific questions "
                    "using the conversation history for context. "
                    "Return ONLY the rewritten question. Do not answer it. "
                    "Do not include any labels, prefixes, or the history itself in your output."
                ),
            },
            {
                "role": "user",
                "content": f"Conversation history:\n{history_text}\n\nFollow-up question: {query}\n\nStandalone question:",
            },
        ]
        result = llm_model.invoke(rewrite_messages)
        new_query = result.content.strip()
    else:
        new_query = query

    relevant_docs = retriever.invoke(new_query)
    llm_request = f"""
    based on the following documents, answer the question below.
    If you don't know the answer, just say that you don't know, don't try to make up an answer.
    documents:
    {chr(10).join(f"- {doc.page_content}" for doc in relevant_docs)}
    question:
    {new_query}
    """
    message = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": llm_request}
    ]
    result = llm_model.invoke(message)
    chat_history.append({"role": "user", "content": new_query})
    chat_history.append({"role": "assistant", "content": result.content})

    del chat_history[:-MAX_HISTORY]
    return result.content

def start_chat():
    print("Ask me anything!")
    while True:
        query = input("Enter your query: (type 'exit' to end the conversation)")
        if query.lower() == "exit":
            print("Goodbye!")
            break
        answer = answer_question(query, chat_history)
        print(answer)

if __name__ == "__main__":
    start_chat()