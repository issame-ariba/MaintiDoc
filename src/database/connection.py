import os
import re
from pathlib import Path

import psycopg
from dotenv import load_dotenv

# Chemin racine du projet
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Charger les variables du fichier .env
load_dotenv(PROJECT_ROOT / ".env")

# Mots de passe par défaut interdits (valeurs faibles / exemples)
_FORBIDDEN_DEFAULT_PASSWORDS = {
    "change_me", "password", "admin", "root", "postgres",
    "", None,
}


def _validate_db_password(password: str | None) -> None:
    """Rejeter les mots de passe par défaut ou absents."""
    if password is None or str(password).strip() == "":
        raise ValueError(
            "DB_PASSWORD est requis. Fournir une valeur via le fichier .env "
            "ou la variable d'environnement DB_PASSWORD (jamais de valeur par défaut)."
        )
    if str(password).strip().lower() in _FORBIDDEN_DEFAULT_PASSWORDS:
        raise ValueError(
            f"DB_PASSWORD utilise une valeur par défaut interdite ({password!r}). "
            "Veuillez définir un mot de passe fort et unique."
        )


def connection_params(dbname: str | None = None, connect_timeout: int = 5) -> dict:
    """Paramètres validés de la base PostgreSQL MaintiDoc."""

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

    _validate_db_password(os.getenv("DB_PASSWORD"))

    return dict(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT")),
        dbname=dbname or os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        connect_timeout=connect_timeout,
    )


def get_connection(dbname: str | None = None, connect_timeout: int = 5):
    """Créer une connexion à la base PostgreSQL MaintiDoc."""
    return psycopg.connect(**connection_params(dbname, connect_timeout))