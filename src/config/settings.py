import os
from pathlib import Path               # Path is a class that represents a directory path(basically numbers for int, directory for Path)

from dotenv import load_dotenv


load_dotenv()

APP_NAME = "PaperMind AI"

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma"

HF_MODEL_REPO_ID = os.getenv("HF_MODEL_REPO_ID", "deepseek-ai/DeepSeek-V4-Flash")
HF_FALLBACK_MODEL_REPO_IDS = [
    model.strip()
    for model in os.getenv(
        "HF_FALLBACK_MODEL_REPO_IDS",
        "meta-llama/Llama-3.1-8B-Instruct,Qwen/Qwen3-Coder-Next,XiaomiMiMo/MiMo-V2.5-Pro",
    ).split(",")
    if model.strip()
]
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-2.0-flash")
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

for directory in (DATA_DIR, UPLOAD_DIR, CHROMA_DIR):
    directory.mkdir(parents=True, exist_ok=True)
