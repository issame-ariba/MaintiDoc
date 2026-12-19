"""Tests non destructifs pour le module d'authentification (A.1).

Ces tests créent un utilisateur avec une adresse e-mail unique et le
supprennent à la fin : aucune donnée existante n'est modifiée ni supprimée.

Exécution :
    python -m unittest src.database.test_auth -v
"""

from __future__ import annotations

import unittest

from src.database.connection import get_connection
from src.database.models import (
    ROLE_RESPONSABLE,
    ROLE_TECHNICIEN,
    create_user,
    delete_user,
    get_user_by_email,
    get_user_role,
    init_auth_tables,
    verify_password,
)

TEST_EMAIL = "auth.test.a.1@example.com"
TEST_PASSWORD = "MaintiDocTest2026!"
WRONG_PASSWORD = "MauvaisMotDePasse99!"


class TestAuth(unittest.TestCase):
    """Tests du modèle Utilisateur + Rôle + hash Argon2id."""

    @classmethod
    def setUpClass(cls):
        """S'assurer que la table users existe avant les tests."""
        init_auth_tables()
        # Nettoyage préventif : supprimer l'utilisateur de test s'il existe
        # (ex. exécution antérieure interrompue avant le tearDown).
        delete_user(TEST_EMAIL)

    @classmethod
    def tearDownClass(cls):
        """Nettoyer l'utilisateur de test après tous les tests."""
        delete_user(TEST_EMAIL)

    def test_01_create_user_technicien(self):
        """Création d'un utilisateur rôle technicien."""
        user = create_user(TEST_EMAIL, TEST_PASSWORD, ROLE_TECHNICIEN)
        self.assertEqual(user["email"], TEST_EMAIL)
        self.assertEqual(user["role"], ROLE_TECHNICIEN)
        self.assertTrue(user["is_active"])
        self.assertIsNotNone(user["created_at"])
        self.assertIsNotNone(user["id"])

    def test_02_password_not_stored_in_clear(self):
        """Le mot de passe n'est jamais stocké en clair."""
        user = get_user_by_email(TEST_EMAIL)
        self.assertIsNotNone(user)
        self.assertNotIn("password_hash", user)

    def test_03_verify_password_correct(self):
        """Vérification d'un mot de passe correct retourne True."""
        self.assertTrue(verify_password(TEST_EMAIL, TEST_PASSWORD))

    def test_04_verify_password_wrong(self):
        """Vérification d'un mot de passe incorrect retourne False."""
        self.assertFalse(verify_password(TEST_EMAIL, WRONG_PASSWORD))

    def test_05_verify_password_unknown_user(self):
        """Vérification pour un utilisateur inexistant retourne False."""
        self.assertFalse(verify_password("nobody.never@example.com", TEST_PASSWORD))

    def test_06_create_user_responsable(self):
        """Création d'un utilisateur rôle responsable."""
        resp_email = "auth.test.responsable.1@example.com"
        try:
            user = create_user(resp_email, TEST_PASSWORD, ROLE_RESPONSABLE)
            self.assertEqual(user["role"], ROLE_RESPONSABLE)
            self.assertEqual(get_user_role(resp_email), ROLE_RESPONSABLE)
        finally:
            delete_user(resp_email)

    def test_07_duplicate_email_rejected(self):
        """Un e-mail en double est rejeté."""
        with self.assertRaises(ValueError):
            create_user(TEST_EMAIL, TEST_PASSWORD, ROLE_TECHNICIEN)

    def test_08_invalid_role_rejected(self):
        """Un rôle invalide est rejeté."""
        with self.assertRaises(ValueError):
            create_user("auth.test.badrole.1@example.com", TEST_PASSWORD, "admin")

    def test_09_short_password_rejected(self):
        """Un mot de passe trop court est rejeté."""
        with self.assertRaises(ValueError):
            create_user("auth.test.short.1@example.com", "short", ROLE_TECHNICIEN)

    def test_10_invalid_email_rejected(self):
        """Un e-mail invalide est rejeté."""
        with self.assertRaises(ValueError):
            create_user("pas-un-email", TEST_PASSWORD, ROLE_TECHNICIEN)

    def test_11_password_hash_is_argon2id(self):
        """Le hash stocké utilise l'algorithme Argon2id."""
        init_auth_tables()
        with get_connection() as conn:
            conn.autocommit = True
            row = conn.execute(
                "SELECT password_hash FROM users WHERE email = %s",
                (TEST_EMAIL,),
            ).fetchone()
        self.assertIsNotNone(row)
        self.assertTrue(row[0].startswith("$argon2id$"), f"Hash attendu Argon2id, obtenu : {row[0][:30]}...")

    def test_12_existing_models_unchanged(self):
        """Les modèles de maintenance existants fonctionnent toujours."""
        from src.database.models import init_maintenance_tables, list_machines
        init_maintenance_tables()
        machines = list_machines()
        self.assertIsInstance(machines, list)
        self.assertGreaterEqual(len(machines), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
