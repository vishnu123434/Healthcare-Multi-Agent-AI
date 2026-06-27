import os
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# Load .env
load_dotenv()

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "vectordb")

# Load Embedding Model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load ChromaDB
vector_db = Chroma(
    persist_directory=DB_PATH,
    embedding_function=embedding_model
)

retriever = vector_db.as_retriever(search_kwargs={"k": 3})

# Load Groq LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

print("\nHealthcare AI Assistant Started!")
print("Type 'exit' to quit.\n")

while True:

    question = input("You: ")

    if question.lower() == "exit":
        break

    docs = retriever.invoke(question)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a healthcare assistant.

Answer ONLY from the provided context.
If the answer is not present, reply:
"I don't have enough information."

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    print("\nAI:\n")
    print(response.content)
    print("\n" + "-" * 70 + "\n")