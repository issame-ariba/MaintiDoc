"""
Service de maintenance de démonstration (Étape 3 — données simulées, base réelle).

Couche métier appelée par le serveur MCP (et uniquement par lui pour la
création de tickets). Les données d'équipements sont simulées mais stockées
dans la base PostgreSQL du projet.

Workflow de ticket (validation humaine obligatoire) :
    1. create_draft()          brouillon (ticket_drafts, statut 'pending') — aucun ticket
    2. approve_draft()         clic explicite de l'utilisateur sur le contenu affiché :
                               émission d'un jeton signé (contenu exact + utilisateur
                               + expiration + jti)
    3. create_ticket()         (appelé par l'outil MCP create_ticket) vérifie le jeton,
                               consomme le jti dans la MÊME transaction que l'insertion
                               du ticket ; rejouer le jeton renvoie le même ticket
                               (idempotence, aucun doublon).
    cancel_draft()             annulation explicite.

Migrations : uniquement additives (CREATE TABLE IF NOT EXISTS, ADD COLUMN IF
NOT EXISTS, remplacement de la contrainte de rôle pour ajouter 'lecteur').
Aucune table ni ligne existante n'est supprimée.
"""

from __future__ import annotations

import threading
from datetime import datetime, timezone

from src.database.connection import get_connection
from src.security.permissions import AuthorizationError, check_machine_access, log_access
from src.security.tokens import TokenError, content_hash, issue_approval_token, verify_approval_token

ROLES = ("lecteur", "technicien", "responsable")
TICKET_ROLES = ("technicien", "responsable")
OPEN_STATUSES = ("ouvert", "en_cours")
MAX_TITLE = 120
MAX_DESCRIPTION = 2000
PRIORITIES = ("basse", "moyenne", "haute", "critique")

_init_lock = threading.Lock()
_initialized = False

# Équipements de démonstration (correspondent au corpus data/corpus)
DEMO_MACHINES = [
    ("PMP-101", "Pompe hydraulique principale", "Atelier A — Ligne 1", "haute"),
    ("PMP-102", "Pompe de circulation eau glacée", "Utilités — Froid", "normale"),
    ("PMP-103", "Pompe de relevage des effluents", "Station effluents", "normale"),
    ("PMP-104", "Pompe doseuse de process", "Atelier A — Ligne 2", "haute"),
    ("CMP-204", "Compresseur d'air industriel", "Atelier B — Utilités", "haute"),
    ("CMP-205", "Compresseur d'air de secours", "Atelier B — Utilités", "normale"),
    ("CMP-206", "Compresseur haute pression", "Atelier C", "haute"),
    ("CMP-207", "Compresseur à vitesse variable", "Atelier C", "normale"),
    ("CNV-305", "Convoyeur à bande automatisé", "Zone Conditionnement", "normale"),
]
DEMO_INTERVENTIONS = [
    ("PMP-101", "2026-06-02", "A. Benali", "Fuite garniture > 10 gouttes/min",
     "Remplacement garniture GM-35, serrage fouloir 42 N.m", "cloturee"),
    ("PMP-102", "2026-09-14", "K. Amrani", "Voyant orange A21 température palier",
     "Appoint huile palier, contrôle vibratoire 2,9 mm/s", "cloturee"),
    ("PMP-103", "2026-11-28", "M. Tazi", "Alarme A07 niveau bas bâche",
     "Nettoyage poire de niveau", "cloturee"),
    ("CMP-205", "2026-10-21", "S. El Idrissi", "Code E14 filtre à air colmaté",
     "Remplacement filtre à air", "cloturee"),
    ("CMP-206", "2026-12-01", "Y. Ouazzani", "Code E31 pression refoulement excessive",
     "Recalibrage pressostat", "cloturee"),
    ("CMP-207", "2026-12-09", "A. Benali", "Code E45 ventilateur variateur",
     "Remplacement ventilateur armoire VSD", "cloturee"),
]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def init_schema() -> None:
    """Migrations additives idempotentes (voir docstring du module)."""
    global _initialized
    if _initialized:
        return
    with _init_lock:
        if _initialized:
            return
        from src.database.models import init_auth_tables, init_maintenance_tables
        from src.security.permissions import init_audit_tables

        init_auth_tables()
        init_maintenance_tables()
        init_audit_tables()
        with get_connection() as conn:
            conn.autocommit = True
            # Rôle 'lecteur' (lecture seule) : remplace la contrainte CHECK (non destructif)
            conn.execute("ALTER TABLE users DROP CONSTRAINT IF EXISTS users_role_check")
            conn.execute("ALTER TABLE users ADD CONSTRAINT users_role_check "
                         "CHECK (role IN ('lecteur','technicien','responsable'))")
            for col, typ in (("created_by", "TEXT"), ("approved_by", "TEXT"), ("approved_at", "TEXT"),
                             ("approval_jti", "TEXT"), ("content_hash", "TEXT"), ("draft_id", "INTEGER")):
                conn.execute(f"ALTER TABLE maintenance_tickets ADD COLUMN IF NOT EXISTS {col} {typ}")
            conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS maintenance_tickets_approval_jti_uq "
                         "ON maintenance_tickets (approval_jti) WHERE approval_jti IS NOT NULL")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ticket_drafts (
                    id            SERIAL PRIMARY KEY,
                    user_email    TEXT NOT NULL,
                    equipment_id  TEXT NOT NULL REFERENCES machines(code),
                    title         TEXT NOT NULL,
                    description   TEXT NOT NULL,
                    priority      TEXT NOT NULL DEFAULT 'moyenne',
                    content_hash  TEXT NOT NULL,
                    status        TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending','approved','created','cancelled')),
                    source        TEXT,
                    created_at    TEXT NOT NULL,
                    updated_at    TEXT NOT NULL,
                    ticket_id     INTEGER
                )""")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS approval_tokens (
                    jti         TEXT PRIMARY KEY,
                    draft_id    INTEGER NOT NULL,
                    user_email  TEXT NOT NULL,
                    issued_at   TEXT NOT NULL,
                    expires_at  BIGINT NOT NULL,
                    used_at     TEXT,
                    ticket_id   INTEGER
                )""")
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO machines (code, nom, zone, criticite) VALUES (%s,%s,%s,%s) "
                    "ON CONFLICT (code) DO NOTHING", DEMO_MACHINES)
                for row in DEMO_INTERVENTIONS:
                    exists = cur.execute(
                        "SELECT 1 FROM interventions WHERE machine_code=%s AND date_inter=%s AND symptome=%s",
                        (row[0], row[1], row[3])).fetchone()
                    if not exists:
                        cur.execute(
                            "INSERT INTO interventions (machine_code, date_inter, technicien, symptome, "
                            "action_menee, statut) VALUES (%s,%s,%s,%s,%s,%s)", row)
        _initialized = True


def _user_row(email: str) -> dict | None:
    with get_connection() as conn:
        row = conn.execute("SELECT id, email, role, is_active FROM users WHERE email=%s",
                           (email.strip().lower(),)).fetchone()
    return dict(zip(("id", "email", "role", "is_active"), row)) if row else None


def resolve_actor(email: str) -> dict:
    """Utilisateur existant ET actif, sinon refus (identité vérifiée en base)."""
    init_schema()
    user = _user_row(email or "")
    if not user or not user["is_active"]:
        raise AuthorizationError("Accès refusé : utilisateur inconnu ou désactivé.")
    if user["role"] not in ROLES:
        raise AuthorizationError("Accès refusé : rôle inconnu.")
    return user


def _audit(action: str, user: dict, granted: bool, reason: str) -> None:
    try:
        log_access(action, user.get("email"), user.get("role"), granted, reason)
    except Exception:
        pass


def _require(user: dict, roles: tuple[str, ...], action: str, equipment_id: str = "") -> None:
    try:
        if user["role"] not in roles:
            raise AuthorizationError(f"Accès refusé : rôle '{user['role']}' non autorisé pour {action}.")
        if equipment_id:
            check_machine_access(user, equipment_id)
    except AuthorizationError as exc:
        _audit(action, user, False, str(exc))
        raise


def _machine_exists(equipment_id: str) -> bool:
    with get_connection() as conn:
        return conn.execute("SELECT 1 FROM machines WHERE code=%s", (equipment_id,)).fetchone() is not None


def normalize_equipment(equipment_id: str) -> str:
    code = (equipment_id or "").strip().upper()
    import re

    if not re.fullmatch(r"[A-Z]{2,5}-\d{2,5}", code):
        raise ValueError(f"Identifiant d'équipement invalide : {equipment_id!r} (ex. PMP-101).")
    return code


# ---------------------------------------------------------------------------
# Consultations
# ---------------------------------------------------------------------------
def get_equipment_history(actor: dict, equipment_id: str, limit: int = 20) -> dict:
    code = normalize_equipment(equipment_id)
    _require(actor, TICKET_ROLES, "get_equipment_history", code)
    with get_connection() as conn:
        m = conn.execute("SELECT code, nom, zone, criticite FROM machines WHERE code=%s", (code,)).fetchone()
        rows = conn.execute(
            "SELECT id, date_inter, technicien, symptome, action_menee, statut FROM interventions "
            "WHERE machine_code=%s ORDER BY date_inter DESC, id DESC LIMIT %s",
            (code, max(1, min(int(limit), 50)))).fetchall()
    if not m:
        raise ValueError(f"Équipement inconnu : {code}")
    _audit("get_equipment_history", actor, True, f"{code}: {len(rows)} interventions")
    return {
        "equipment_id": code,
        "equipment": dict(zip(("code", "nom", "zone", "criticite"), m)),
        "interventions": [dict(zip(("id", "date", "technicien", "symptome", "action", "statut"), r))
                          for r in rows],
    }


def get_open_tickets(actor: dict, equipment_id: str | None = None) -> dict:
    code = normalize_equipment(equipment_id) if equipment_id else ""
    _require(actor, TICKET_ROLES, "get_open_tickets", code)
    sql = ("SELECT id, machine_code, titre, description, priorite, statut, cree_le, created_by, "
           "approved_by, approved_at FROM maintenance_tickets WHERE statut = ANY(%s)")
    params: list = [list(OPEN_STATUSES)]
    if code:
        sql += " AND machine_code=%s"
        params.append(code)
    with get_connection() as conn:
        rows = conn.execute(sql + " ORDER BY id DESC", params).fetchall()
    keys = ("id", "equipment_id", "title", "description", "priority", "status", "created_at",
            "created_by", "approved_by", "approved_at")
    tickets = [dict(zip(keys, r)) for r in rows]
    if actor["role"] != "responsable":       # périmètre machines du technicien
        allowed = []
        for t in tickets:
            try:
                check_machine_access(actor, t["equipment_id"])
                allowed.append(t)
            except AuthorizationError:
                pass
        tickets = allowed
    _audit("get_open_tickets", actor, True, f"{code or 'all'}: {len(tickets)} tickets")
    return {"equipment_id": code or None, "count": len(tickets), "tickets": tickets}


# ---------------------------------------------------------------------------
# Brouillons et approbation humaine
# ---------------------------------------------------------------------------
def _validate_content(title: str, description: str, priority: str) -> tuple[str, str, str]:
    title, description = (title or "").strip(), (description or "").strip()
    if not title or len(title) > MAX_TITLE:
        raise ValueError(f"Titre requis (1 à {MAX_TITLE} caractères).")
    if not description or len(description) > MAX_DESCRIPTION:
        raise ValueError(f"Description requise (1 à {MAX_DESCRIPTION} caractères).")
    priority = (priority or "moyenne").lower()
    return title, description, priority if priority in PRIORITIES else "moyenne"


def _draft_dict(row) -> dict:
    keys = ("id", "user_email", "equipment_id", "title", "description", "priority", "content_hash",
            "status", "source", "created_at", "updated_at", "ticket_id")
    return dict(zip(keys, row))


_DRAFT_COLS = ("id, user_email, equipment_id, title, description, priority, content_hash, status, "
               "source, created_at, updated_at, ticket_id")


def create_draft(actor: dict, equipment_id: str, title: str, description: str,
                 priority: str = "moyenne", source: str = "api") -> dict:
    """Préparer un brouillon. N'écrit AUCUN ticket."""
    init_schema()
    code = normalize_equipment(equipment_id)
    _require(actor, TICKET_ROLES, "create_draft", code)
    title, description, priority = _validate_content(title, description, priority)
    if not _machine_exists(code):
        raise ValueError(f"Équipement inconnu : {code}")
    now = _now()
    with get_connection() as conn:
        row = conn.execute(
            f"INSERT INTO ticket_drafts (user_email, equipment_id, title, description, priority, "
            f"content_hash, status, source, created_at, updated_at) "
            f"VALUES (%s,%s,%s,%s,%s,%s,'pending',%s,%s,%s) RETURNING {_DRAFT_COLS}",
            (actor["email"], code, title, description, priority,
             content_hash(code, title, description), source, now, now)).fetchone()
        conn.commit()
    _audit("create_draft", actor, True, f"brouillon #{row[0]} {code}")
    return _draft_dict(row)


def get_draft(actor: dict, draft_id: int) -> dict:
    init_schema()
    with get_connection() as conn:
        row = conn.execute(f"SELECT {_DRAFT_COLS} FROM ticket_drafts WHERE id=%s", (int(draft_id),)).fetchone()
    if not row:
        raise ValueError(f"Brouillon #{draft_id} introuvable.")
    draft = _draft_dict(row)
    if draft["user_email"] != actor["email"] and actor["role"] != "responsable":
        _audit("get_draft", actor, False, f"brouillon #{draft_id} d'un autre utilisateur")
        raise AuthorizationError("Accès refusé : ce brouillon appartient à un autre utilisateur.")
    return draft


def list_drafts(actor: dict, status: str = "pending") -> list[dict]:
    init_schema()
    with get_connection() as conn:
        rows = conn.execute(f"SELECT {_DRAFT_COLS} FROM ticket_drafts WHERE user_email=%s AND status=%s "
                            "ORDER BY id DESC LIMIT 20", (actor["email"], status)).fetchall()
    return [_draft_dict(r) for r in rows]


def approve_draft(actor: dict, draft_id: int, expected_content_hash: str | None = None) -> dict:
    """Approbation humaine explicite : seul l'auteur du brouillon peut l'approuver.

    ``expected_content_hash`` (optionnel mais transmis par les interfaces) est
    l'empreinte du contenu AFFICHÉ à l'utilisateur : si le brouillon a changé
    entre l'affichage et le clic, l'approbation est refusée.
    Retourne le jeton signé à usage unique (jamais transmis au LLM).
    """
    draft = get_draft(actor, draft_id)
    _require(actor, TICKET_ROLES, "approve_draft", draft["equipment_id"])
    if draft["user_email"] != actor["email"]:
        _audit("approve_draft", actor, False, f"brouillon #{draft_id} d'un autre utilisateur")
        raise AuthorizationError("Seul l'auteur du brouillon peut approuver son contenu.")
    if draft["status"] != "pending":
        raise ValueError(f"Brouillon #{draft_id} non approuvable (statut : {draft['status']}).")
    if expected_content_hash and expected_content_hash != draft["content_hash"]:
        _audit("approve_draft", actor, False, f"contenu affiché différent du brouillon #{draft_id}")
        raise TokenError("Le contenu approuvé ne correspond pas au brouillon enregistré.")
    token, claims = issue_approval_token(actor["email"], draft["id"], draft["equipment_id"],
                                         draft["title"], draft["description"])
    with get_connection() as conn:
        updated = conn.execute(
            "UPDATE ticket_drafts SET status='approved', updated_at=%s WHERE id=%s AND status='pending'",
            (_now(), draft["id"])).rowcount
        if updated != 1:
            conn.rollback()
            raise ValueError(f"Brouillon #{draft_id} déjà traité.")
        conn.execute("INSERT INTO approval_tokens (jti, draft_id, user_email, issued_at, expires_at) "
                     "VALUES (%s,%s,%s,%s,%s)",
                     (claims["jti"], draft["id"], actor["email"], _now(), claims["exp"]))
        conn.commit()
    _audit("approve_draft", actor, True, f"brouillon #{draft_id} approuvé, jti={claims['jti'][:8]}…")
    return {"draft": {**draft, "status": "approved"}, "approval_token": token,
            "expires_at": claims["exp"], "jti": claims["jti"]}


def cancel_draft(actor: dict, draft_id: int) -> dict:
    draft = get_draft(actor, draft_id)
    if draft["user_email"] != actor["email"]:
        raise AuthorizationError("Seul l'auteur du brouillon peut l'annuler.")
    if draft["status"] not in ("pending", "approved"):
        raise ValueError(f"Brouillon #{draft_id} non annulable (statut : {draft['status']}).")
    with get_connection() as conn:
        conn.execute("UPDATE ticket_drafts SET status='cancelled', updated_at=%s WHERE id=%s",
                     (_now(), draft["id"]))
        # Un jeton déjà émis devient inutilisable
        conn.execute("UPDATE approval_tokens SET used_at=%s WHERE draft_id=%s AND used_at IS NULL",
                     ("cancelled " + _now(), draft["id"]))
        conn.commit()
    _audit("cancel_draft", actor, True, f"brouillon #{draft_id} annulé")
    return {**draft, "status": "cancelled"}


# ---------------------------------------------------------------------------
# Création effective (appelée par l'outil MCP create_ticket)
# ---------------------------------------------------------------------------
_TICKET_COLS = ("id, machine_code, titre, description, priorite, statut, cree_le, created_by, "
                "approved_by, approved_at, approval_jti, draft_id")


def _ticket_dict(row) -> dict:
    keys = ("id", "equipment_id", "title", "description", "priority", "status", "created_at",
            "created_by", "approved_by", "approved_at", "approval_jti", "draft_id")
    return dict(zip(keys, row))


def create_ticket(actor: dict, equipment_id: str, title: str, description: str,
                  approval_token: str) -> dict:
    """Créer le ticket SI ET SEULEMENT SI le jeton d'approbation est valide.

    Contrôles : rôle et périmètre machine, signature/audience/expiration du
    jeton, identité de l'approbateur == appelant, contenu exact, brouillon
    approuvé, jti non consommé (verrou FOR UPDATE). Rejouer un jeton déjà
    consommé retourne le ticket existant (idempotence) sans en créer d'autre.
    """
    init_schema()
    code = normalize_equipment(equipment_id)
    _require(actor, TICKET_ROLES, "create_ticket", code)
    title, description = (title or "").strip(), (description or "").strip()
    try:
        claims = verify_approval_token(approval_token, actor_email=actor["email"],
                                       equipment_id=code, title=title, description=description)
    except TokenError as exc:
        _audit("create_ticket", actor, False, str(exc))
        raise
    with get_connection() as conn:
        tok = conn.execute("SELECT jti, draft_id, user_email, used_at, ticket_id FROM approval_tokens "
                           "WHERE jti=%s FOR UPDATE", (claims["jti"],)).fetchone()
        if not tok or tok[2] != actor["email"] or tok[1] != claims["draft_id"]:
            conn.rollback()
            _audit("create_ticket", actor, False, "jti inconnu (jeton non émis par le serveur)")
            raise TokenError("approval_token inconnu du serveur.")
        if tok[3] is not None:
            if tok[4] is not None:     # rejeu : même ticket, aucun doublon
                row = conn.execute(f"SELECT {_TICKET_COLS} FROM maintenance_tickets WHERE id=%s",
                                   (tok[4],)).fetchone()
                conn.rollback()
                _audit("create_ticket", actor, True, f"rejeu idempotent -> ticket #{tok[4]}")
                return {"status": "already_created", "idempotent": True, "ticket": _ticket_dict(row)}
            conn.rollback()
            _audit("create_ticket", actor, False, "jeton révoqué (brouillon annulé)")
            raise TokenError("approval_token révoqué (brouillon annulé).")
        draft = conn.execute("SELECT status FROM ticket_drafts WHERE id=%s FOR UPDATE",
                             (claims["draft_id"],)).fetchone()
        if not draft or draft[0] != "approved":
            conn.rollback()
            raise TokenError("Brouillon non approuvé ou annulé.")
        now = _now()
        row = conn.execute(
            f"INSERT INTO maintenance_tickets (machine_code, titre, description, priorite, statut, cree_le, "
            f"created_by, approved_by, approved_at, approval_jti, content_hash, draft_id, valide_par, valide_le) "
            f"SELECT equipment_id, title, description, priority, 'ouvert', %s, user_email, %s, %s, %s, "
            f"content_hash, id, %s, %s FROM ticket_drafts WHERE id=%s RETURNING {_TICKET_COLS}",
            (now, actor["email"], now, claims["jti"], actor["email"], now, claims["draft_id"])).fetchone()
        conn.execute("UPDATE approval_tokens SET used_at=%s, ticket_id=%s WHERE jti=%s",
                     (now, row[0], claims["jti"]))
        conn.execute("UPDATE ticket_drafts SET status='created', ticket_id=%s, updated_at=%s WHERE id=%s",
                     (row[0], now, claims["draft_id"]))
        conn.commit()
    _audit("create_ticket", actor, True, f"ticket #{row[0]} créé ({code}) après approbation")
    return {"status": "created", "idempotent": False, "ticket": _ticket_dict(row)}


def assign_machines(email: str, codes: list[str]) -> None:
    """Affecter un périmètre machines à un technicien (administration / démo)."""
    init_schema()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.executemany("INSERT INTO user_machines (user_email, machine_code) VALUES (%s,%s) "
                            "ON CONFLICT DO NOTHING", [(email.lower(), c.upper()) for c in codes])
        conn.commit()
