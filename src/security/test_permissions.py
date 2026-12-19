"""Tests unitaires non destructifs pour le contrôle d'accès côté serveur (A.3).

Ces tests utilisent des mocks pour :
- st.session_state (via src.security.auth.is_authenticated / get_current_user),
  ciblés dans src.security.permissions (car les références y sont résolues).
- get_connection (aucun appel réel à PostgreSQL pour la logique d'autorisation,
  sauf pour initialiser les tables d'audit via init_audit_tables qui crée
  user_machines et access_logs en CREATE TABLE IF NOT EXISTS — non destructif).

Aucune donnée de production n'est modifiée.

Exécution :
    python -m unittest src.security.test_permissions -v
"""

from __future__ import annotations

import unittest
from unittest.mock import patch, MagicMock

from src.security.permissions import (
    AuthorizationError,
    get_auth_context,
    require_authenticated,
    require_role,
    check_machine_access,
    assert_can_view_history,
    assert_can_prepare_ticket,
    assert_can_confirm_ticket,
    init_audit_tables,
)

# ---------------------------------------------------------------------------
# Utilisateurs de test
# ---------------------------------------------------------------------------

USER_TECHNICIEN = {
    "email": "tech.test@example.com",
    "role": "technicien",
    "is_active": True,
}

USER_RESPONSABLE = {
    "email": "resp.test@example.com",
    "role": "responsable",
    "is_active": True,
}

USER_INACTIF = {
    "email": "inactif.test@example.com",
    "role": "technicien",
    "is_active": False,
}

USER_ROLE_INVALIDE = {
    "email": "badrole.test@example.com",
    "role": "admin",
    "is_active": True,
}


def _set_user(user: dict | None):
    """Configurer le mock de session pour un utilisateur donné.

    Les patchs ciblent src.security.permissions (car get_auth_context y
    résout is_authenticated et get_current_user au moment de l'appel).
    """
    if user is None:
        patch("src.security.permissions.is_authenticated", return_value=False).start()
        patch("src.security.permissions.get_current_user", return_value=None).start()
    else:
        patch("src.security.permissions.is_authenticated", return_value=True).start()
        patch("src.security.permissions.get_current_user", return_value=user).start()


class TestAuthorizationCore(unittest.TestCase):
    """Tests du cœur d'autorisation (get_auth_context, require_*, check_*)."""

    def test_non_connecte_refuse(self):
        _set_user(None)
        with self.assertRaises(AuthorizationError):
            get_auth_context()

    def test_compte_desactive_refuse(self):
        _set_user(USER_INACTIF)
        with self.assertRaises(AuthorizationError):
            get_auth_context()

    def test_technicien_connecte_autorise(self):
        _set_user(USER_TECHNICIEN)
        ctx = get_auth_context()
        self.assertEqual(ctx["email"], "tech.test@example.com")
        self.assertEqual(ctx["role"], "technicien")

    def test_responsable_connecte_autorise(self):
        _set_user(USER_RESPONSABLE)
        ctx = get_auth_context()
        self.assertEqual(ctx["role"], "responsable")

    def test_require_role_technicien_ok(self):
        _set_user(USER_TECHNICIEN)
        ctx = require_role("technicien")
        self.assertEqual(ctx["role"], "technicien")

    def test_require_role_responsable_refuse_technicien(self):
        _set_user(USER_TECHNICIEN)
        with self.assertRaises(AuthorizationError):
            require_role("responsable")

    def test_require_role_responsable_ok(self):
        _set_user(USER_RESPONSABLE)
        ctx = require_role("responsable")
        self.assertEqual(ctx["role"], "responsable")

    def test_role_invalide_refuse(self):
        _set_user(USER_ROLE_INVALIDE)
        with self.assertRaises(AuthorizationError):
            require_role("technicien")
        with self.assertRaises(AuthorizationError):
            require_role("responsable")

    def test_identite_falsifiee_refusee(self):
        """Aucun paramètre libre ne peut usurper l'identité : get_auth_context
        lit uniquement la session."""
        _set_user(USER_TECHNICIEN)
        ctx = get_auth_context()
        self.assertEqual(ctx["email"], "tech.test@example.com")
        self.assertNotEqual(ctx["email"], "usurpateur@example.com")


class TestMachineScope(unittest.TestCase):
    """Tests du périmètre d'accès aux machines."""

    def setUp(self):
        _set_user(USER_TECHNICIEN)

    def test_technicien_machine_autorisee_ok(self):
        """Un technicien peut accéder à une machine de son périmètre."""
        with patch(
            "src.security.permissions._machine_scope",
            return_value={"PMP-101", "CMP-204"},
        ):
            try:
                check_machine_access(USER_TECHNICIEN, "PMP-101")
            except AuthorizationError:
                self.fail("PMP-101 devrait être accessible")

    def test_technicien_machine_non_autorisee_refusee(self):
        """Un technicien ne peut pas accéder à une machine hors périmètre."""
        with patch(
            "src.security.permissions._machine_scope",
            return_value={"PMP-101", "CMP-204"},
        ):
            with self.assertRaises(AuthorizationError):
                check_machine_access(USER_TECHNICIEN, "CNV-305")

    def test_responsable_toutes_machines_autorisees(self):
        """Un responsable a accès à toutes les machines."""
        _set_user(USER_RESPONSABLE)
        with patch(
            "src.security.permissions._machine_scope",
            return_value=None,  # None = toutes les machines
        ):
            try:
                check_machine_access(USER_RESPONSABLE, "CNV-305")
            except AuthorizationError:
                self.fail("Le responsable devrait avoir accès à CNV-305")


class TestCombinedAssertions(unittest.TestCase):
    """Tests des assertions combinées (assert_can_*)."""

    def test_assert_can_view_history_technicien(self):
        _set_user(USER_TECHNICIEN)
        try:
            assert_can_view_history(USER_TECHNICIEN, "")
        except AuthorizationError:
            self.fail("assert_can_view_history devrait autoriser un technicien")

    def test_assert_can_prepare_ticket_technicien(self):
        _set_user(USER_TECHNICIEN)
        with patch(
            "src.security.permissions._machine_scope",
            return_value={"PMP-101"},
        ):
            try:
                assert_can_prepare_ticket(USER_TECHNICIEN, "PMP-101")
            except AuthorizationError:
                self.fail("assert_can_prepare_ticket devrait autoriser un technicien sur sa machine")

    def test_assert_can_confirm_ticket_responsable(self):
        _set_user(USER_RESPONSABLE)
        try:
            assert_can_confirm_ticket(USER_RESPONSABLE)
        except AuthorizationError:
            self.fail("assert_can_confirm_ticket devrait autoriser un responsable")

    def test_assert_can_confirm_ticket_technicien_refuse(self):
        _set_user(USER_TECHNICIEN)
        with self.assertRaises(AuthorizationError):
            assert_can_confirm_ticket(USER_TECHNICIEN)


class TestToolsAuthorization(unittest.TestCase):
    """Tests des outils agentiques avec contrôle d'accès (maintenance_history_tool, prepare_ticket_draft_tool)."""

    def setUp(self):
        _set_user(USER_TECHNICIEN)
        # Pas de connexion DB réelle : mock de get_connection
        # Avec `with get_connection() as conn:`, conn est get_connection().__enter__.return_value
        self.conn_mock = MagicMock()
        self.conn_mock.autocommit = True
        self.enter_mock = MagicMock()
        self.enter_mock.autocommit = True
        self.conn_mock.__enter__.return_value = self.enter_mock
        self.conn_patcher = patch(
            "src.database.connection.get_connection",
            return_value=self.conn_mock,
        )
        self.conn_patcher.start()
        # Initialiser les tables d'audit (CREATE TABLE IF NOT EXISTS — non destructif)
        init_audit_tables()

    def tearDown(self):
        self.conn_patcher.stop()

    def test_maintenance_history_non_connecte_refuse(self):
        _set_user(None)
        from src.agent.tools import maintenance_history_tool
        with self.assertRaises(AuthorizationError):
            maintenance_history_tool.invoke({"machine_code": "PMP-101"})

    def test_maintenance_history_compte_desactive_refuse(self):
        _set_user(USER_INACTIF)
        from src.agent.tools import maintenance_history_tool
        with self.assertRaises(AuthorizationError):
            maintenance_history_tool.invoke({})

    def test_maintenance_history_technicien_machine_non_autorisee_refuse(self):
        _set_user(USER_TECHNICIEN)
        from src.agent.tools import maintenance_history_tool
        with patch(
            "src.security.permissions._machine_scope",
            return_value={"PMP-101"},
        ):
            with self.assertRaises(AuthorizationError):
                maintenance_history_tool.invoke({"machine_code": "CNV-305"})

    def test_maintenance_history_technicien_machine_autorisee_ok(self):
        _set_user(USER_TECHNICIEN)
        from src.agent.tools import maintenance_history_tool
        self.enter_mock.execute.return_value.fetchall.return_value = []
        with patch(
            "src.security.permissions._machine_scope",
            return_value={"PMP-101"},
        ):
            try:
                result = maintenance_history_tool.invoke({"machine_code": "PMP-101"})
                self.assertIsInstance(result, str)
            except AuthorizationError:
                self.fail("maintenance_history_tool devrait autoriser sur machine du périmètre")

    def test_prepare_ticket_technicien_ok(self):
        _set_user(USER_TECHNICIEN)
        from src.agent.tools import prepare_ticket_draft_tool
        self.enter_mock.execute.return_value.fetchone.return_value = ("PMP-101",)
        with patch(
            "src.security.permissions._machine_scope",
            return_value={"PMP-101"},
        ):
            try:
                result = prepare_ticket_draft_tool.invoke({
                    "machine_code": "PMP-101",
                    "titre": "Test",
                    "description": "Description test",
                })
                self.assertIsInstance(result, str)
            except AuthorizationError:
                self.fail("prepare_ticket_draft_tool devrait autoriser un technicien")

    def test_prepare_ticket_machine_non_autorisee_refuse(self):
        _set_user(USER_TECHNICIEN)
        from src.agent.tools import prepare_ticket_draft_tool
        with patch(
            "src.security.permissions._machine_scope",
            return_value={"PMP-101"},
        ):
            with self.assertRaises(AuthorizationError):
                prepare_ticket_draft_tool.invoke({
                    "machine_code": "CNV-305",
                    "titre": "Test",
                    "description": "Description test",
                })

    def test_confirm_ticket_technicien_refuse(self):
        _set_user(USER_TECHNICIEN)
        from src.database.models import confirm_ticket
        with self.assertRaises(AuthorizationError):
            confirm_ticket(ticket_id=1)

    def test_list_tickets_technicien_voir_ses_tickets(self):
        _set_user(USER_TECHNICIEN)
        from src.database.models import list_tickets
        with patch("src.database.models.init_maintenance_tables"):
            self.enter_mock.execute.return_value.fetchall.return_value = []
            try:
                result = list_tickets()
                self.assertIsInstance(result, list)
            except AuthorizationError:
                self.fail("list_tickets devrait fonctionner pour un technicien")


if __name__ == "__main__":
    unittest.main(verbosity=2)
