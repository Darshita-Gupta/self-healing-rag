import os
import streamlit as st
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
    st.error("❌ GROQ_API_KEY not found in .env file")
    st.stop()

# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(
    page_title="Self-Healing RAG",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Self-Healing RAG Chatbot")
st.write("Ask questions from your uploaded documents.")

# ----------------------------
# Embeddings
# ----------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ----------------------------
# Vector DB
# ----------------------------
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# ----------------------------
# LLM
# ----------------------------
llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model="llama-3.1-8b-instant"
)

# ----------------------------
# Prompt
# ----------------------------
prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context, say:
"I don't have enough information in the provided documents."

Context:
{context}

Question:
{question}

Answer:
""")

# ----------------------------
# 🔥 SELF-HEALING FUNCTIONS
# ----------------------------

def rewrite_query(query):
    """Improve query for better retrieval"""
    response = llm.invoke(f"""
Rewrite this question for better document search.

Question: {query}

Return only the improved search query.
""")
    return response.content.strip()


def retrieve_with_healing(query):
    """
    Self-healing retrieval:
    1. Try original query
    2. If weak, rewrite and retry
    """

    docs = retriever.invoke(query)

    # Step 1: if good results, return
    if len(docs) > 0:
        return docs, query

    # Step 2: rewrite query
    improved_query = rewrite_query(query)

    docs = retriever.invoke(improved_query)

    return docs, improved_query


def ask_rag(question):
    # 🔥 Self-healing retrieval
    docs, final_query = retrieve_with_healing(question)

    # Build context
    context = "\n\n".join([doc.page_content for doc in docs])

    # Extract sources
    sources = list(set([
        doc.metadata.get("source", "Unknown")
        for doc in docs
    ]))

    # Prompt
    messages = prompt.format_messages(
        context=context,
        question=question
    )

    # LLM response
    response = llm.invoke(messages)

    return response.content, sources, final_query


# ----------------------------
# User Input
# ----------------------------
user_question = st.text_input("💬 Ask your question")

# ----------------------------
# Output
# ----------------------------
if user_question:

    with st.spinner("Thinking... 🤖"):

        answer, sources, final_query = ask_rag(user_question)

    st.subheader("🤖 AI Answer")
    st.write(answer)

    st.subheader("🔎 Rewritten / Final Query")
    st.write(final_query)

    st.subheader("📚 Sources Used")
    for source in sources:
        st.write(f"- {source}")