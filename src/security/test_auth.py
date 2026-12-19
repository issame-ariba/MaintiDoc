"""Tests unitaires non destructifs pour le module d'authentification Streamlit (A.2).

Ces tests utilisent des mocks pour :
- st.session_state (dictionnaire isolé, pas de session Streamlit réelle)
- verify_password et get_user_by_email (pas d'appel à PostgreSQL)

Aucune donnée de production n'est modifiée.

Exécution :
    python -m unittest src.security.test_auth -v
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import streamlit as st

from src.security import auth


class TestAuthenticate(unittest.TestCase):
    """Tests de la fonction authenticate (logique métier)."""

    def test_authenticate_success_technicien(self):
        with patch("src.security.auth.verify_password", return_value=True), patch(
            "src.security.auth.get_user_by_email",
            return_value={"email": "tech@example.com", "role": "technicien", "is_active": True},
        ):
            result = auth.authenticate("tech@example.com", "MotDePasse123!")
        self.assertIsNotNone(result)
        self.assertEqual(result["email"], "tech@example.com")
        self.assertEqual(result["role"], "technicien")
        self.assertTrue(result["is_active"])

    def test_authenticate_success_responsable(self):
        with patch("src.security.auth.verify_password", return_value=True), patch(
            "src.security.auth.get_user_by_email",
            return_value={"email": "resp@example.com", "role": "responsable", "is_active": True},
        ):
            result = auth.authenticate("resp@example.com", "MotDePasse123!")
        self.assertEqual(result["role"], "responsable")

    def test_authenticate_wrong_password(self):
        with patch("src.security.auth.verify_password", return_value=False):
            result = auth.authenticate("tech@example.com", "mauvais")
        self.assertIsNone(result)

    def test_authenticate_inactive_user(self):
        with patch("src.security.auth.verify_password", return_value=True), patch(
            "src.security.auth.get_user_by_email",
            return_value={"email": "tech@example.com", "role": "technicien", "is_active": False},
        ):
            result = auth.authenticate("tech@example.com", "MotDePasse123!")
        self.assertIsNone(result)

    def test_authenticate_unknown_email(self):
        with patch("src.security.auth.verify_password", return_value=True), patch(
            "src.security.auth.get_user_by_email", return_value=None
        ):
            result = auth.authenticate("inconnu@example.com", "MotDePasse123!")
        self.assertIsNone(result)

    def test_authenticate_empty_credentials(self):
        self.assertIsNone(auth.authenticate("", "pwd"))
        self.assertIsNone(auth.authenticate("a@b.com", ""))
        self.assertIsNone(auth.authenticate("", ""))

    def test_authenticate_does_not_reveal_email_existence(self):
        """Même comportement (None) si email inconnu ou mot de passe faux."""
        with patch("src.security.auth.verify_password", return_value=False):
            r1 = auth.authenticate("existe@example.com", "faux")
        with patch("src.security.auth.verify_password", return_value=True), patch(
            "src.security.auth.get_user_by_email", return_value=None
        ):
            r2 = auth.authenticate("inconnu@example.com", "pwd")
        self.assertIsNone(r1)
        self.assertIsNone(r2)


class TestSessionManagement(unittest.TestCase):
    """Tests de gestion de session (st.session_state isolé)."""

    def setUp(self):
        self.session_state = {}
        self.patcher = patch("src.security.auth.st.session_state", self.session_state)
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()

    def test_login_user_sets_session(self):
        auth.login_user("tech@example.com", "technicien")
        self.assertTrue(self.session_state[auth._SESSION_AUTH])
        self.assertEqual(self.session_state[auth._SESSION_EMAIL], "tech@example.com")
        self.assertEqual(self.session_state[auth._SESSION_ROLE], "technicien")

    def test_is_authenticated_false_initially(self):
        self.assertFalse(auth.is_authenticated())

    def test_is_authenticated_true_after_login(self):
        auth.login_user("tech@example.com", "technicien")
        self.assertTrue(auth.is_authenticated())

    def test_get_current_user_none_before_login(self):
        self.assertIsNone(auth.get_current_user())

    def test_get_current_user_after_login(self):
        auth.login_user("tech@example.com", "technicien")
        user = auth.get_current_user()
        self.assertEqual(user["email"], "tech@example.com")
        self.assertEqual(user["role"], "technicien")

    def test_get_current_role_none_before_login(self):
        self.assertIsNone(auth.get_current_role())

    def test_get_current_role_after_login(self):
        auth.login_user("tech@example.com", "responsable")
        self.assertEqual(auth.get_current_role(), "responsable")

    def test_is_authorized_false_before_login(self):
        self.assertFalse(auth.is_authorized("technicien"))
        self.assertFalse(auth.is_authorized("responsable"))

    def test_is_authorized_true_matching_role(self):
        auth.login_user("tech@example.com", "technicien")
        self.assertTrue(auth.is_authorized("technicien"))
        self.assertFalse(auth.is_authorized("responsable"))

    def test_is_authorized_true_responsable(self):
        auth.login_user("resp@example.com", "responsable")
        self.assertTrue(auth.is_authorized("responsable"))
        self.assertFalse(auth.is_authorized("technicien"))

    def test_logout_user_clears_session(self):
        auth.login_user("tech@example.com", "technicien")
        auth.logout_user()
        self.assertFalse(auth.is_authenticated())
        self.assertNotIn(auth._SESSION_AUTH, self.session_state)
        self.assertNotIn(auth._SESSION_EMAIL, self.session_state)
        self.assertNotIn(auth._SESSION_ROLE, self.session_state)


class TestRequireAuth(unittest.TestCase):
    """Tests de la fonction require_auth (contrôle d'accès)."""

    def setUp(self):
        self.session_state = {}
        self.patcher = patch("src.security.auth.st.session_state", self.session_state)
        self.patcher.start()
        self.stop_patcher = patch("src.security.auth.st.stop")
        self.stop_patcher.start()
        self.rerun_patcher = patch("src.security.auth.st.rerun")
        self.rerun_patcher.start()

    def tearDown(self):
        self.patcher.stop()
        self.stop_patcher.stop()
        self.rerun_patcher.stop()

    def test_require_auth_refused_when_not_authenticated(self):
        with patch("src.security.auth.render_login_form", return_value=False):
            result = auth.require_auth()
        self.assertFalse(result)

    def test_require_auth_allowed_when_authenticated(self):
        auth.login_user("tech@example.com", "technicien")
        result = auth.require_auth()
        self.assertTrue(result)

    def test_require_auth_blocks_after_logout(self):
        auth.login_user("tech@example.com", "technicien")
        auth.logout_user()
        with patch("src.security.auth.render_login_form", return_value=False):
            result = auth.require_auth()
        self.assertFalse(result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
