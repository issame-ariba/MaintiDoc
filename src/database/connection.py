import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

# Chemin racine du projet
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Charger les variables du fichier .env
load_dotenv(PROJECT_ROOT / ".env")


def get_connection():
    """Créer une connexion à la base PostgreSQL MaintiDoc."""

    required_vars = [
        "DB_HOST",
        "DB_PORT",
        "DB_NAME",
        "DB_USER",
        "DB_PASSWORD",
    ]

    missing = [var for var in required_vars if not os.getenv(var)]

    if missing:
        raise ValueError(
            f"Variables manquantes dans .env : {', '.join(missing)}"
        )

    return psycopg.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT")),
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
    )