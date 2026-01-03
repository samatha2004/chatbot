# ------------------------------
# Load environment variables
# ------------------------------
# This loads variables from the .env file into the environment
# Example: API keys, secrets, etc.
from dotenv import load_dotenv
load_dotenv()


# ------------------------------
# Import required libraries
# ------------------------------

# Generates unique IDs for each document chunk
from uuid import uuid4

# Loads all PDFs from a directory
from langchain_community.document_loaders import PyPDFDirectoryLoader

# Splits large text into smaller overlapping chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Converts text into numerical vectors (embeddings)
from langchain_community.embeddings import HuggingFaceEmbeddings

# Chroma is the vector database used to store embeddings
from langchain_chroma import Chroma


# ------------------------------
# Configuration paths
# ------------------------------

# Folder where your PDFs are stored
DATA_PATH = "data"

# Folder where ChromaDB stores vector data on disk
CHROMA_PATH = "chroma_db"


# ------------------------------
# Initialize Embeddings Model
# ------------------------------
# This model converts text → vector (list of numbers)
# all-MiniLM-L6-v2 is:
# - Fast
# - Free
# - Very commonly used for RAG
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ------------------------------
# Initialize Chroma Vector Store
# ------------------------------
# This connects (or creates) a Chroma database on disk
# collection_name = logical group of documents
vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings,
    persist_directory=CHROMA_PATH,
)


# ------------------------------
# Load PDF documents
# ------------------------------
# Reads all PDFs inside the "data/" folder
loader = PyPDFDirectoryLoader(DATA_PATH)

# Loads PDF content into LangChain Document objects
raw_documents = loader.load()


# ------------------------------
# Split documents into chunks
# ------------------------------
# Why split?
# - LLMs have context limits
# - Smaller chunks improve retrieval accuracy
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,      # max characters per chunk
    chunk_overlap=100    # overlap to preserve context
)

# Convert PDFs → chunks
chunks = text_splitter.split_documents(raw_documents)


# ------------------------------
# Create unique IDs for each chunk
# ------------------------------
# Chroma requires unique IDs for storage
ids = [str(uuid4()) for _ in chunks]


# ------------------------------
# Store chunks into ChromaDB
# ------------------------------
# This step:
# 1️⃣ Converts text → embeddings
# 2️⃣ Stores vectors on disk
vector_store.add_documents(chunks, ids)

print("✅ Documents ingested successfully")
