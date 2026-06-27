import os

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# -------------------------------
# Paths
# -------------------------------
DATA_PATH = "health-data"
DB_PATH = "vectordb"

# -------------------------------
# Load PDFs
# -------------------------------
print("Loading PDF documents...")

loader = PyPDFDirectoryLoader(DATA_PATH)
documents = loader.load()

print(f"Loaded {len(documents)} pages.")

# -------------------------------
# Split Documents
# -------------------------------
print("Splitting documents...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks.")

# -------------------------------
# Embedding Model
# -------------------------------
print("Loading embedding model...")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------------------------------
# Create Chroma Vector Database
# -------------------------------
print("Creating ChromaDB...")

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory=DB_PATH
)

vector_db.persist()

print("===================================")
print("Vector Database Created Successfully!")
print(f"Location : {DB_PATH}")
print("===================================")