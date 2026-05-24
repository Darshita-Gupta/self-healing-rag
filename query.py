import os
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(" GROQ_API_KEY not found in .env")

# ----------------------------
# Embedding model
# ----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ----------------------------
# Load Chroma vector database
# ----------------------------
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# ----------------------------
# Load Groq LLM
# ----------------------------
llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model="llama-3.1-8b-instant"
)

# ----------------------------
# Prompt Template
# ----------------------------
prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant.

Answer the question using ONLY the provided context.

Rules:
- Give clear and slightly detailed answers
- Explain in simple language
- If the answer is not present in the context, say:
  "I don't have enough information in the provided documents."

Context:
{context}

Question:
{question}

Answer:
""")

# ----------------------------
# RAG Function
# ----------------------------
def ask_rag(question: str):
    docs = retriever.invoke(question)

    print("\n SOURCES USED:")

    for i, doc in enumerate(docs, 1):
        print(f"{i}.", doc.metadata["source"])

    context = "\n\n".join([d.page_content for d in docs])

    # Create prdompt messages
    messages = prompt.format_messages(
        context=context,
        question=question
    )

    # Generate response
    response = llm.invoke(messages)

    return response.content

# ----------------------------
# Chat Loop
# ----------------------------
if __name__ == "__main__":

    print("\n🔥 Self-Healing RAG Chat Ready 🔥")
    print("Type 'exit' to stop\n")

    while True:

        query = input("You: ")

        if query.lower() in ["exit", "quit"]:
            print("\n👋 Goodbye!")
            break

        answer = ask_rag(query)

        print("\nAI:", answer)
        print("-" * 50)