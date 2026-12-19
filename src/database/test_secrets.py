"""Tests non destructifs pour la protection des secrets (A.4).

Vérifie que get_connection rejette les mots de passe par défaut/faibles
et qu'aucun mot de passe n'est stocké en dur dans le code de configuration.

Exécution :
    python -m unittest src.database.test_secrets -v
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from src.database.connection import _validate_db_password


class TestSecrets(unittest.TestCase):
    """Tests de validation du mot de passe PostgreSQL."""

    def test_password_none_rejected(self):
        with self.assertRaises(ValueError):
            _validate_db_password(None)

    def test_password_empty_rejected(self):
        with self.assertRaises(ValueError):
            _validate_db_password("")

    def test_password_change_me_rejected(self):
        with self.assertRaises(ValueError):
            _validate_db_password("change_me")

    def test_password_password_rejected(self):
        with self.assertRaises(ValueError):
            _validate_db_password("password")

    def test_password_admin_rejected(self):
        with self.assertRaises(ValueError):
            _validate_db_password("admin")

    def test_password_strong_accepted(self):
        # Ne doit pas lever d'exception
        _validate_db_password("MdpComplexe123!@#")

    def test_env_example_has_no_default_password(self):
        """L'exemple .env ne doit pas contenir de valeur par défaut pour DB_PASSWORD."""
        from pathlib import Path

        example = Path(__file__).resolve().parents[2] / ".env.example"
        content = example.read_text(encoding="utf-8")
        # La ligne DB_PASSWORD doit être commentée ou vide
        for line in content.splitlines():
            if line.strip().startswith("DB_PASSWORD="):
                self.fail(".env.example contient une valeur DB_PASSWORD en dur")


if __name__ == "__main__":
    unittest.main(verbosity=2)
