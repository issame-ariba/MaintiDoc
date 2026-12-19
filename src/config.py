"""
Configuration centrale de MaintiDoc (RAG multimodal agentique).

Toutes les valeurs peuvent être surchargées dans le fichier .env.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

# --- Dossiers -------------------------------------------------------------
DATA_DIR = PROJECT_ROOT / "data"
PDF_DIR = DATA_DIR / "pdf"
PROCESSED_DIR = DATA_DIR / "processed"      # un sous-dossier par PDF
QUERY_IMAGES_DIR = DATA_DIR / "queries"     # images envoyées par l'utilisateur
CHROMA_DIR = DATA_DIR / "chroma_db"
REPORTS_DIR = PROJECT_ROOT / "reports"

DEFAULT_PDF = PDF_DIR / "compressors" / "manuals" / "atlas_copco_compressed_air_manual.pdf"

# --- Modèle d'embedding multimodal (CLIP via open_clip) -------------------
CLIP_MODEL_NAME = os.getenv("CLIP_MODEL_NAME", "ViT-B-32")
CLIP_PRETRAINED = os.getenv("CLIP_PRETRAINED", "laion2b_s34b_b79k")
# CPU par défaut : le GPU reste disponible pour les LLM servis par Ollama.
CLIP_DEVICE = os.getenv("CLIP_DEVICE", "cpu")

# Découpage : fragments courts compatibles avec la fenêtre de 77 tokens de CLIP
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "60"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "10"))

# --- Base vectorielle ---------------------------------------------------
# "chroma" (par défaut) ou "pgvector" (PostgreSQL, variables DB_* du .env)
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "chroma").lower()
# Changer de modèle CLIP => changer de collection (embeddings incompatibles)
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "maintidoc_clip_vit_b32")

# --- LLM / VLM locaux via Ollama ---------------------------------------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:14b")          # cerveau (MIND)
VLM_MODEL = os.getenv("VLM_MODEL", "qwen2.5vl:3b")       # vision
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

# Limite d'appels d'outils par question (évite les boucles infinies)
MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS", "4"))

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
