import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Groq API
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
LLM_MODEL = "openai/gpt-oss-20b"

# Embedding
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ChromaDB
COLLECTION_NAME = "document_data"
PERSIST_DIRECTORY = "./chroma"
DISTANCE_METRIC = "cosine"

# PDF
BASE_DIR = Path(__file__).resolve().parent

PDF_FILE = BASE_DIR / "understanding_llms_and_rag.pdf"

# Text splitting
CHUNK_SIZE = 250
CHUNK_OVERLAP = 40

# Retrieval
TOP_K = 3
RAG_DISTANCE_THRESHOLD = 0.75

# Conversation
MAX_HISTORY_MESSAGES = 10

# LLM
LLM_TEMPERATURE = 0.2
ROUTER_TEMPERATURE = 0.0
MAX_COMPLETION_TOKENS = 900


def validate_config():
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is missing from .env")

    if not Path(PDF_FILE).is_file():
        raise FileNotFoundError(
            f"PDF file not found: {PDF_FILE}"
        )
