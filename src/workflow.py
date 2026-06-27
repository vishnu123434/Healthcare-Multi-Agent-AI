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

# -------------------------
# Memory / Rewrite Agent
# -------------------------

def rewrite_query(state):

    print("\nMemory Agent...\n")

    history = "\n".join(conversation_history[-6:])

    prompt = f"""
You are a Query Rewrite Agent.

Your ONLY responsibility is pronoun resolution.

Previous Conversation:
{history}

Current Question:
{state["question"]}

IMPORTANT RULES

1. Rewrite ONLY if the CURRENT QUESTION contains one of these words:

- it
- its
- they
- them
- their
- this disease
- this condition
- this illness
- these
- those

2. If NONE of these words appear,
RETURN THE ORIGINAL QUESTION EXACTLY.

3. NEVER rewrite a complete question.

4. NEVER add diseases from previous conversation.

5. NEVER combine multiple diseases.

6. NEVER infer relationships.

7. NEVER add words like:
   - related to
   - in diabetes
   - in hypertension
   - associated with
   - for diabetes patients
   - regarding hypertension

8. NEVER paraphrase.

9. If the user asks:

What is hypertension?

Return EXACTLY

What is hypertension?

10. If the user asks:

Explain infection control

Return EXACTLY

Explain infection control

11. If previous conversation is

User:
What is diabetes?

Current:
What are its symptoms?

Return:

What are diabetes symptoms?

12. If previous conversation is

User:
Explain hypertension

Current:
How is it treated?

Return:

How is hypertension treated?

13. Output ONLY the rewritten question.

No explanations.
No markdown.
No quotes.
"""

    rewritten = llm.invoke(prompt).content.strip()

    # Remove accidental quotes
    rewritten = rewritten.strip('"').strip("'")

    # Safety check:
    # If the original question has NO pronouns,
    # ignore the LLM output and keep the original.

    pronouns = [
        " it ",
        " its ",
        " they ",
        " them ",
        " their ",
        "this disease",
        "this condition",
        "this illness",
        "these",
        "those"
    ]

    original = " " + state["question"].lower() + " "

    has_pronoun = any(p in original for p in pronouns)

    if not has_pronoun:
        rewritten = state["question"]

    print("Original :", state["question"])
    print("Rewritten:", rewritten)

    return {
        "question": rewritten,
        "context": "",
        "answer": "",
        "sources": [],
        "verified": False
    }
#------------
import json
import re

def planner(state):

    print("\nPlanning Agent...\n")

    prompt = f"""
You are a Healthcare Planning Agent.

Your ONLY job is to classify the CURRENT user question.

DO NOT answer the question.

DO NOT use previous conversation.

DO NOT infer related diseases.

DO NOT infer relationships.

DO NOT expand the question.

DO NOT add diseases that are medically related.

Use ONLY the CURRENT QUESTION.

--------------------------------

Identify:

1. Topic
2. Intent
3. Topics (if multiple diseases/topics exist)
4. Required Subtopics
5. 2-3 Search Queries

--------------------------------

Rules

• Topic must be exactly what the user asks.

• Never invent another disease.

• Never append another disease.

• Never combine topics unless the question explicitly contains multiple topics.

• Never assume context from previous questions.

--------------------------------

Question:
What is diabetes?

Return

{{
"intent":"Definition",
"topic":"Diabetes",
"topics":["Diabetes"],
"subtopics":["Definition"],
"queries":[
"what is diabetes",
"diabetes definition"
]
}}

--------------------------------

Question:
What are diabetes symptoms?

Return

{{
"intent":"Symptoms",
"topic":"Diabetes",
"topics":["Diabetes"],
"subtopics":["Symptoms"],
"queries":[
"diabetes symptoms",
"symptoms of diabetes"
]
}}

--------------------------------

Question:
Explain diabetes

Return

{{
"intent":"Explanation",
"topic":"Diabetes",
"topics":["Diabetes"],
"subtopics":[
"Definition",
"Symptoms",
"Causes",
"Treatment",
"Prevention",
"Complications"
],
"queries":[
"diabetes overview",
"diabetes complete guide"
]
}}

--------------------------------

Question:
Explain infection control

Return

{{
"intent":"Explanation",
"topic":"Infection Control",
"topics":["Infection Control"],
"subtopics":[
"Definition",
"Methods",
"Prevention",
"Guidelines"
],
"queries":[
"infection control",
"infection control guidelines",
"infection prevention"
]
}}

--------------------------------

Question:
Explain infection control in diabetes and hypertension

Return

{{
"intent":"Explanation",
"topic":"Infection Control",
"topics":[
"Diabetes",
"Hypertension"
],
"subtopics":[
"Definition",
"Methods",
"Prevention",
"Guidelines"
],
"queries":[
"infection control in diabetes",
"infection control in hypertension",
"infection control diabetes hypertension"
]
}}

--------------------------------

Return ONLY valid JSON.

Format:

{{
"intent":"",
"topic":"",
"topics":[],
"subtopics":[],
"queries":[]
}}

No markdown.

No explanation.

Question:

{state["question"]}
"""

    response = llm.invoke(prompt)

    print("\nRaw Planner Output:")
    print(response.content)

    text = response.content.strip()

    if text.startswith("```"):
        text = text.replace("```json", "")
        text = text.replace("```", "")
        text = text.strip()

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if not match:
        raise ValueError(f"Planner returned invalid JSON:\n{text}")

    plan = json.loads(match.group())

    # Ensure 'topics' always exists
    if "topics" not in plan or not plan["topics"]:
        plan["topics"] = [plan["topic"]]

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
#------------------------------
def router(state):

    print("\nRouter Agent...\n")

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

    categories = state.get("categories") or [state["category"]]
    categories = [c.lower() for c in categories]

    print("=" * 60)
    print("Selected Categories:", categories)
    print("=" * 60)
    print("Searching Category Keywords:", categories)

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

        if any(cat in source for cat in categories):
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
if __name__ == "__main__":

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