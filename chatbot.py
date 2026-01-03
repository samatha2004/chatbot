import os
import gradio as gr
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ---------------- CONFIG ----------------
load_dotenv()

CHROMA_PATH = "chroma_db"
SIMILARITY_THRESHOLD = 0.35
TOP_K = 5

# ---------------- EMBEDDINGS ----------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ---------------- LLM ----------------
llm = ChatGroq(
    model_name="llama-3.3-70b-versatile",
    temperature=0.5,
    api_key=os.getenv("GROQ_API_KEY")
)

# ---------------- VECTOR DB ----------------
vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
    persist_directory=CHROMA_PATH,
)

# ---------------- RAG ANSWER ----------------
def rag_answer(message, history, docs_with_scores):
    knowledge = ""
    for doc, _ in docs_with_scores:
        knowledge += doc.page_content + "\n\n"

    prompt = f"""
You are an assistant that answers strictly from the given context.
If the answer is not present, say "I don't know".

Question: {message}

Conversation history: {history}

Context:
{knowledge}
"""

    partial = ""
    for chunk in llm.stream(prompt):
        partial += chunk.content
        yield partial

# ---------------- GENERAL ANSWER ----------------
def general_answer(message, history):
    prompt = f"""
You are a helpful AI assistant.
Answer using your general knowledge.

Question: {message}
Conversation history: {history}
"""

    partial = ""
    for chunk in llm.stream(prompt):
        partial += chunk.content
        yield partial

# ---------------- STREAM RESPONSE ----------------
def stream_response(message, history):
    if not message:
        return

    docs_with_scores = vector_store.similarity_search_with_score(
        message, k=TOP_K
    )

    # 🔀 DECISION LOGIC
    if not docs_with_scores or docs_with_scores[0][1] > SIMILARITY_THRESHOLD:
        print("➡️ FALLBACK: GENERAL AI")
        yield from general_answer(message, history)
    else:
        print("➡️ RAG MODE: DOCUMENT")
        yield from rag_answer(message, history, docs_with_scores)

# ---------------- UI ----------------
chatbot = gr.ChatInterface(
    stream_response,
    textbox=gr.Textbox(
        placeholder="Ask something...",
        container=False,
        autoscroll=True,
        scale=7
    ),
)

chatbot.launch()
