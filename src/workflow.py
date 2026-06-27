import os
from typing import TypedDict

from dotenv import load_dotenv

from langgraph.graph import StateGraph, END
from sentence_transformers import CrossEncoder
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

load_dotenv()
conversation_history = []

# -------------------------
# Paths
# -------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "vectordb")

# -------------------------
# Embeddings
# -------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# -------------------------
# Vector DB
# -------------------------

vector_db = Chroma(
    persist_directory=DB_PATH,
    embedding_function=embedding_model
)

retriever = vector_db.as_retriever(search_kwargs={"k": 10})

# -------------------------
# Groq
# -------------------------

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# -------------------------
# Graph State
# -------------------------

from typing import TypedDict, List

class GraphState(TypedDict):
    question: str
    context: str
    answer: str
    sources: list
    verified: bool
    category: str
    plan: dict
    queries: list

#-------------------------
#  Rewrite-query Agent
#-------------------------
def rewrite_query(state):

    print("\nMemory Agent...\n")

    history = "\n".join(conversation_history[-6:])

    prompt = f"""
You are a Memory Agent.

Previous Conversation:
{history}

Current Question:
{state["question"]}

If the question contains pronouns like:
- it
- its
- they
- their
- this disease
- this condition

Rewrite the question by replacing the pronoun with the correct disease/topic from the previous conversation.

If the question is already complete, return it unchanged.

Return ONLY the rewritten question.
"""

    rewritten = llm.invoke(prompt).content.strip()

    print("Rewritten Query:", rewritten)

    return {
    "question": rewritten,
    "context": "",
    "answer": "",
    "sources": [],
    "verified": False
}
#------------------------------
# Planner Agent
#-----------------------------
import json

def planner(state):

    print("\nPlanning Agent...\n")

    prompt = f"""
You are a Planning Agent.

Analyze the user's healthcare question carefully.

Your job is to identify ONLY the information the user is asking for.

Rules:

1. If the user asks "What is diabetes?"
Return ONLY:
- Definition

2. If the user asks for symptoms,
Return ONLY:
- Symptoms

3. If the user asks for causes,
Return ONLY:
- Causes

4. If the user asks for prevention,
Return ONLY:
- Prevention

5. If the user asks for treatment,
Return ONLY:
- Treatment

6. If the user asks for complications,
Return ONLY:
- Complications

7. If the user asks "Tell me everything about diabetes" or "Explain diabetes",
then include all relevant subtopics.

Do NOT include extra subtopics that the user did not ask for.

Return ONLY valid JSON in this format:

{{
    "intent":"Definition",
    "topic":"Diabetes",
    "subtopics":["Definition"],
    "queries":[
        "what is diabetes",
        "diabetes definition"
    ]
}}

Question:
{state["question"]}
"""

    response = llm.invoke(prompt)

    print("\nRaw Planner Output:")
    print(response.content)

    # Remove markdown if LLM returns ```json ... ```
    text = response.content.strip()

    if text.startswith("```"):
        text = text.replace("```json", "").replace("```", "").strip()

    plan = json.loads(text)

    print("\nPlanner Result:")
    print(plan)

    return {
        "question": state["question"],
        "plan": plan,
        "queries": plan["queries"],
        "context": "",
        "answer": "",
        "sources": [],
        "verified": False
    }
#----------------------------
def router(state):

    print("\nRouter Agent...\n")

    # Use the planner's topic directly
    category = state["plan"]["topic"]

    print("Selected Category:", category)

    return {
        "question": state["question"],
        "category": category,
        "plan": state["plan"],
        "queries": state["queries"],
        "context": "",
        "answer": "",
        "sources": [],
        "verified": False
    }
#-------------------------------------
# -------------------------
# Retriever Agent
# -------------------------

def retrieve(state):

    print("\nRetriever Agent...\n")

    category = state["category"].lower()

    print("=" * 60)
    print("Selected Category :", state["category"])
    print("=" * 60)
    print("Searching Category:", category)

    # -------------------------
    # Retrieve documents
    # -------------------------

    all_docs = []

    for query in state["queries"]:

        print("Searching:", query)

        docs = retriever.invoke(query)

        all_docs.extend(docs)

    docs = all_docs

    # -------------------------
    # Remove duplicate chunks
    # -------------------------

    unique_docs = {}

    for doc in docs:

        key = (
            doc.metadata.get("source"),
            doc.metadata.get("page")
        )

        unique_docs[key] = doc

    docs = list(unique_docs.values())

    # -------------------------
    # Rerank retrieved chunks
    # -------------------------

    if docs:

        pairs = [
            (state["question"], doc.page_content)
            for doc in docs
        ]

        scores = reranker.predict(pairs)

        doc_scores = list(zip(docs, scores))

        doc_scores.sort(
            key=lambda x: x[1],
            reverse=True
        )

        docs = [
            doc
            for doc, score in doc_scores[:3]
        ]

    # -------------------------
    # Filter by category
    # -------------------------

    filtered_docs = []

    for doc in docs:

        source = doc.metadata.get("source", "").lower()

        if "diabetes" in category and "diabetes" in source:
            filtered_docs.append(doc)

        elif "hypertension" in category and "hypertension" in source:
            filtered_docs.append(doc)

        elif "infection" in category and "infection" in source:
            filtered_docs.append(doc)

        elif "general" in category:
            filtered_docs.append(doc)

    if filtered_docs:
        docs = filtered_docs

    # -------------------------
    # Build Context
    # -------------------------

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )

    # -------------------------
    # Build Sources
    # -------------------------

    sources = []
    seen = set()

    for doc in docs:

        file_name = os.path.basename(
            doc.metadata.get("source", "Unknown")
        )

        page = doc.metadata.get("page", 0)

        source = f"{file_name} (Page {page+1})"

        if source not in seen:
            seen.add(source)
            sources.append(source)

    return {
        "question": state["question"],
        "category": state["category"],
        "plan": state["plan"],
        "queries": state["queries"],
        "context": context,
        "sources": sources,
        "verified": False
    }

# Verification Agent
# ---------------
# ----------

def verify(state):

    print("\nVerification Agent...\n")

    context = state["context"].strip()

    if len(context) < 100:

        print("Context not sufficient!")

        return {
            "question": state["question"],
            "category": state["category"],
            "plan": state["plan"],
            "queries": state["queries"],
            "context": state["context"],
            "answer": "I don't have enough information in my knowledge base.",
            "sources": state["sources"],
            "verified": False
        }

    print("Context Verified.")

    return {
    "question": state["question"],
    "category": state["category"],
    "plan": state["plan"],
    "queries": state["queries"],
    "context": state["context"],
    "answer": "",
    "sources": state["sources"],
    "verified": True
}

# -------------------------
# Reasoning Agent
# -------------------------
    
def reason(state):
    if not state["verified"]:
     return state

    print("\nReasoning Agent...\n")


    history = "\n".join(conversation_history[-6:])
    prompt = f"""
You are an expert Healthcare AI Assistant.

Previous Conversation:
{history}
Retrieved Context:
{state["context"]}

Intent:
{state["plan"]["intent"]}

Required Subtopics:
{", ".join(state["plan"]["subtopics"])}

User Question:
{state["question"]}
Instructions:

1. Answer ONLY the user's question.

2. Use ONLY the Required Subtopics listed above.

3. Ignore every other topic present in the context.

4. If Intent is "Definition", explain only the definition.
Do NOT include symptoms, causes, treatment, prevention, complications or types.

5. If Intent is "Symptoms", give only symptoms.

6. If Intent is "Causes", give only causes.

7. If Intent is "Treatment", give only treatment.

8. If Intent is "Prevention", give only prevention.

9. If Intent is "Complications", give only complications.

10. Only if the user asks to explain everything, include all sections.

11. Rewrite in your own words.

12. Remove duplicate information.

13. Never add information that wasn't asked.

14. Never generate extra headings.

15. Never mention page numbers or document names.

If the answer isn't present in the context, reply:
"I don't have enough information in my knowledge base."
Generate a clean, professional healthcare answer.
"""
    response = llm.invoke(prompt)
    
    conversation_history.append(
    f"User: {state['question']}"
)

    conversation_history.append(
    f"Assistant: {response.content}"
)

    return {
    "category": state["category"],
    "plan": state["plan"],
    "queries": state["queries"],
    "verified": True,
    "question": state["question"],
    "context": state["context"],
    "answer": response.content,
    "sources": state["sources"]
}

# -------------------------
# Response Agent
# -------------------------

def respond(state):

    print("\nResponse Agent...\n")

    return state
# -------------------------
# LangGraph
# -------------------------

graph = StateGraph(GraphState)

graph.add_node("planner", planner)
graph.add_node("memory", rewrite_query)
graph.add_node("router", router)
graph.add_node("retrieve", retrieve)
graph.add_node("verify", verify)
graph.add_node("reason", reason)
graph.add_node("respond", respond)



graph.set_entry_point("memory")

graph.add_edge("memory","planner")
graph.add_edge("planner","router")
graph.add_edge("router", "retrieve")
graph.add_edge("retrieve", "verify")
graph.add_edge("verify", "reason")
graph.add_edge("reason", "respond")
graph.add_edge("respond", END)

app = graph.compile()


# -------------------------
# Run
# -------------------------
print("\nHealthcare Multi-Agent AI Started")
print("Type exit to quit\n")

while True:

    question = input("You : ")

    if question.lower() == "exit":
        break

    result = app.invoke(
        {
            "question": question
        }
    )

    print("\nAI:\n")
    print(result["answer"])

    print("\nSources Used:\n")

    for source in result["sources"]:
        print("•", source)

    print("\n" + "=" * 80 + "\n")