import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"

def _resolve_path(env_name, default):
    path = Path(os.getenv(env_name, default))
    return path if path.is_absolute() else BASE_DIR / path


PDF_PATH = _resolve_path("PDF_PATH", RAW_DIR / "constitutionfr.pdf")
CHROMA_PATH = _resolve_path("CHROMA_PATH", VECTORSTORE_DIR)

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

CHAT_MODEL = os.getenv("CHAT_MODEL", "llama-3.1-8b-instant")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))
TOP_K = int(os.getenv("TOP_K", 4))

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing in your .env file")