import os
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ----------------------------
# Load environment variables
# ----------------------------
load_dotenv()


# ----------------------------
# Load and split documents
# ----------------------------
def load_and_split_documents(docs_folder: str):

    all_chunks = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50
    )

    docs_path = Path(docs_folder)

    # Loop through all files
    for file_path in docs_path.iterdir():

        # ----------------------------
        # TXT FILES
        # ----------------------------
        if file_path.suffix == ".txt":

            loader = TextLoader(
                str(file_path),
                encoding="utf-8"
            )

            documents = loader.load()

        # ----------------------------
        # PDF FILES
        # ----------------------------
        elif file_path.suffix == ".pdf":

            loader = PyPDFLoader(str(file_path))

            documents = loader.load()

        # ----------------------------
        # Skip unsupported files
        # ----------------------------
        else:
            continue

        # Split into chunks
        chunks = splitter.split_documents(documents)

        all_chunks.extend(chunks)

        print(f"Loaded {len(chunks)} chunks from {file_path.name}")

    return all_chunks


# ----------------------------
# MAIN
# ----------------------------
if __name__ == "__main__":

    print(" Starting document ingestion...")

    chunks = load_and_split_documents("docs")

    # No documents found
    if not chunks:
        print(" No supported files found in 'docs' folder.")
        exit()

    print(f" Total chunks created: {len(chunks)}")

    # ----------------------------
    # Embedding model
    # ----------------------------
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print(" Creating vectorstore...")

    # ----------------------------
    # Create ChromaDB
    # ----------------------------
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    print(f" Stored {len(chunks)} chunks in ChromaDB.")
    print(" Knowledge base ready!")