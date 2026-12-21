"""
Tickets d'intervention MaintiDoc — workflow avec validation humaine obligatoire.

    BROUILLON ──submit──▶ EN ATTENTE DE VALIDATION ──validate──▶ VALIDÉ ──MCP create_ticket──▶ OT émis
     │  ▲                          │                         (jeton d'approbation signé)
     │  └──────── revise ◀── REFUSÉ ◀──refuse──┘
     └──cancel──▶ ANNULÉ

Règles (vérifiées côté serveur, quel que soit le client : Streamlit, FastAPI,
serveur MCP, agent LangGraph) :
  - préparer / modifier / soumettre : rôles technicien et responsable, dans leur
    périmètre machines ; seul l'auteur (ou un responsable) modifie un brouillon ;
  - valider / refuser : rôle responsable UNIQUEMENT, par une action humaine
    explicite (aucun outil de validation n'est exposé au LLM ni au serveur MCP) ;
  - séparation des tâches : un responsable ne valide pas un ticket qu'il a créé ;
  - la décision porte sur le contenu affiché (empreinte SHA-256 vérifiée) ;
  - un refus exige un motif ; chaque transition est journalisée (ticket_events).
  - la validation émet un JETON D'APPROBATION signé (HMAC, 15 min, usage unique)
    lié au validateur et au contenu exact (équipement, titre, description) ;
    l'outil MCP ``create_ticket(equipment_id, title, description, approval_token)``
    ne crée l'ordre de travail qu'avec ce jeton (idempotent : rejouer le jeton
    renvoie le même ordre, jamais de doublon). L'agent IA n'obtient jamais de jeton.
  - MaintiDoc ne pilote aucun équipement : un ticket validé est une demande
    d'intervention destinée aux équipes, jamais une commande machine.

Stockage : table existante ``maintenance_tickets`` (colonnes ajoutées par
migration additive) + ``ticket_events`` (historique des transitions).
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from datetime import datetime, timezone

from src.database.connection import get_connection
from src.integrations import n8n
from src.security.permissions import AuthorizationError, check_machine_access, log_access

BROUILLON = "brouillon"
EN_ATTENTE = "en_attente_validation"
VALIDE = "valide"
REFUSE = "refuse"
ANNULE = "annule"
STATUSES = (BROUILLON, EN_ATTENTE, VALIDE, REFUSE, ANNULE)
STATUS_LABELS = {BROUILLON: "BROUILLON", EN_ATTENTE: "EN ATTENTE DE VALIDATION", VALIDE: "VALIDÉ",
                 REFUSE: "REFUSÉ", ANNULE: "ANNULÉ"}
# Anciennes valeurs (versions précédentes) affichées dans le nouveau vocabulaire
LEGACY_STATUS = {"draft": BROUILLON, "confirmed": VALIDE, "ouvert": VALIDE, "en_cours": VALIDE}

AUTHOR_ROLES = ("technicien", "responsable")
VALIDATOR_ROLES = ("responsable",)
PRIORITIES = ("basse", "moyenne", "haute", "critique")
ORIGINS = ("humain", "agent_ia", "n8n")
AUTOMATED_CHANNELS = ("agent", "mcp", "n8n")      # jamais de décision ni de soumission par ces canaux
TEXT_FIELDS = ("title", "description", "symptoms", "diagnosis", "probable_cause", "recommended_action")
LIMITS = {"title": 120, "description": 2000, "symptoms": 1000, "diagnosis": 1500, "probable_cause": 1000,
          "recommended_action": 1500}
COLUMNS = {"title": "titre", "description": "description", "symptoms": "symptomes", "diagnosis": "diagnostic",
           "probable_cause": "cause_possible", "recommended_action": "action_recommandee",
           "priority": "priorite"}

_lock = threading.Lock()
_ready = False


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def init_schema() -> None:
    """Migration additive et idempotente (aucune donnée supprimée)."""
    global _ready
    if _ready:
        return
    with _lock:
        if _ready:
            return
        from src.maintenance.service import init_schema as base_schema

        base_schema()
        with get_connection() as conn:
            conn.autocommit = True
            for col, typ in (("symptomes", "TEXT"), ("diagnostic", "TEXT"), ("cause_possible", "TEXT"),
                             ("action_recommandee", "TEXT"), ("sources", "JSONB DEFAULT '[]'::jsonb"),
                             ("origine", "TEXT DEFAULT 'humain'"), ("soumis_par", "TEXT"), ("soumis_le", "TEXT"),
                             ("decision_par", "TEXT"), ("decision_le", "TEXT"), ("motif_decision", "TEXT"),
                             ("mis_a_jour_le", "TEXT"), ("ordre_travail", "TEXT"), ("transmis_le", "TEXT")):
                conn.execute(f"ALTER TABLE maintenance_tickets ADD COLUMN IF NOT EXISTS {col} {typ}")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ticket_events (
                    id          SERIAL PRIMARY KEY,
                    ticket_id   INTEGER NOT NULL REFERENCES maintenance_tickets(id),
                    action      TEXT NOT NULL,
                    actor_email TEXT NOT NULL,
                    actor_role  TEXT,
                    from_status TEXT,
                    to_status   TEXT,
                    comment     TEXT,
                    created_at  TEXT NOT NULL
                )""")
            conn.execute("CREATE INDEX IF NOT EXISTS ticket_events_ticket ON ticket_events (ticket_id)")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ticket_approvals (
                    jti            TEXT PRIMARY KEY,
                    ticket_id      INTEGER NOT NULL REFERENCES maintenance_tickets(id),
                    approver_email TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    issued_at      TEXT NOT NULL,
                    expires_at     BIGINT NOT NULL,
                    used_at        TEXT
                )""")
            conn.execute("""
                INSERT INTO machines (code, nom, zone, criticite) VALUES
                  ('BRG-301', 'Palier à roulements du ventilateur de tirage', 'Chaufferie', 'haute'),
                  ('BRG-302', 'Roulements du moteur de convoyeur', 'Zone Conditionnement', 'normale')
                ON CONFLICT (code) DO NOTHING""")
        n8n.init_schema()
        _ready = True


# ---------------------------------------------------------------------------
# Utilitaires
# ---------------------------------------------------------------------------
def _audit(action: str, actor: dict, granted: bool, reason: str) -> None:
    try:
        log_access(action, actor.get("email"), actor.get("role"), granted, reason)
    except Exception:
        pass


def _deny(actor: dict, action: str, message: str):
    _audit(action, actor, False, message)
    raise AuthorizationError(message)


def _check_actor(actor: dict, roles: tuple[str, ...], action: str) -> None:
    if not actor or not actor.get("email") or not actor.get("is_active", True):
        _deny(actor or {}, action, "Accès refusé : utilisateur non authentifié ou désactivé.")
    if actor.get("role") not in roles:
        _deny(actor, action, f"Accès refusé : le rôle « {actor.get('role')} » ne permet pas l'action {action}.")


def normalize_equipment(equipment_id: str) -> str:
    code = (equipment_id or "").strip().upper()
    if not re.fullmatch(r"[A-Z]{2,5}-\d{2,5}", code):
        raise ValueError(f"Identifiant d'équipement invalide : {equipment_id!r} (ex. PMP-101).")
    return code


def _clean_fields(fields: dict, *, partial: bool = False) -> dict:
    out = {}
    for key in TEXT_FIELDS:
        if key not in fields:
            if not partial and key in ("title", "description"):
                raise ValueError(f"Champ obligatoire manquant : {key}.")
            continue
        value = (fields.get(key) or "").strip()
        if key in ("title", "description") and len(value) < 3:
            raise ValueError(f"Le champ {key} est obligatoire (3 caractères minimum).")
        if len(value) > LIMITS[key]:
            raise ValueError(f"Le champ {key} dépasse {LIMITS[key]} caractères.")
        out[key] = value
    if "priority" in fields and fields["priority"] is not None:
        pr = str(fields["priority"]).lower()
        if pr not in PRIORITIES:
            raise ValueError(f"Priorité invalide : {pr} ({', '.join(PRIORITIES)}).")
        out["priority"] = pr
    return out


def _clean_sources(sources) -> list[dict]:
    clean = []
    for s in (sources or [])[:12]:
        if not isinstance(s, dict):
            continue
        try:
            page = int(s.get("page"))
        except (TypeError, ValueError):
            continue
        clean.append({"document": str(s.get("document") or s.get("title") or s.get("pdf") or "")[:200],
                      "manufacturer": str(s.get("manufacturer") or "")[:60], "page": page,
                      "excerpt": str(s.get("excerpt") or "")[:300]})
    return clean


def content_hash(ticket: dict) -> str:
    """Empreinte du contenu soumis à décision (équipement + champs + sources)."""
    payload = {k: ticket.get(k) or "" for k in ("equipment_id", *TEXT_FIELDS, "priority")}
    payload["sources"] = ticket.get("sources") or []
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


_SELECT = ("id, machine_code, titre, description, symptomes, diagnostic, cause_possible, action_recommandee, "
           "sources, priorite, statut, origine, cree_le, created_by, soumis_par, soumis_le, decision_par, "
           "decision_le, motif_decision, mis_a_jour_le, ordre_travail, transmis_le")
_KEYS = ("id", "equipment_id", "title", "description", "symptoms", "diagnosis", "probable_cause",
         "recommended_action", "sources", "priority", "status", "origin", "created_at", "created_by",
         "submitted_by", "submitted_at", "decided_by", "decided_at", "decision_comment", "updated_at",
         "work_order", "transmitted_at")


def _row(r) -> dict:
    t = dict(zip(_KEYS, r))
    t["status"] = LEGACY_STATUS.get(t["status"], t["status"])
    t["status_label"] = STATUS_LABELS.get(t["status"], t["status"])
    t["sources"] = t["sources"] if isinstance(t["sources"], list) else json.loads(t["sources"] or "[]")
    t["origin"] = t["origin"] or "humain"
    t["content_hash"] = content_hash(t)
    return t


def _event(conn, ticket_id: int, action: str, actor: dict, before: str | None, after: str | None,
           comment: str = "") -> None:
    conn.execute("INSERT INTO ticket_events (ticket_id, action, actor_email, actor_role, from_status, to_status, "
                 "comment, created_at) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
                 (ticket_id, action, actor["email"], actor.get("role"), before, after, comment[:500], _now()))


def _load(conn, ticket_id: int, lock: bool = False) -> dict:
    row = conn.execute(f"SELECT {_SELECT} FROM maintenance_tickets WHERE id=%s" + (" FOR UPDATE" if lock else ""),
                       (int(ticket_id),)).fetchone()
    if not row:
        raise ValueError(f"Ticket #{ticket_id} introuvable.")
    return _row(row)


def _can_see(actor: dict, ticket: dict) -> bool:
    if actor.get("role") == "responsable":
        return True
    if actor.get("role") != "technicien":
        return False
    if ticket.get("created_by") == actor["email"]:
        return True
    try:
        check_machine_access(actor, ticket["equipment_id"])
        return True
    except AuthorizationError:
        return False


# ---------------------------------------------------------------------------
# Opérations
# ---------------------------------------------------------------------------
def create_ticket(actor: dict, equipment_id: str, *, title: str, description: str, symptoms: str = "",
                  diagnosis: str = "", probable_cause: str = "", recommended_action: str = "",
                  sources: list[dict] | None = None, priority: str = "moyenne", origin: str = "humain") -> dict:
    """Préparer un ticket au statut BROUILLON (jamais validé à la création)."""
    init_schema()
    _check_actor(actor, AUTHOR_ROLES, "create_ticket")
    code = normalize_equipment(equipment_id)
    try:
        check_machine_access(actor, code)
    except AuthorizationError as exc:
        _deny(actor, "create_ticket", str(exc))
    fields = _clean_fields({"title": title, "description": description, "symptoms": symptoms,
                            "diagnosis": diagnosis, "probable_cause": probable_cause,
                            "recommended_action": recommended_action, "priority": priority or "moyenne"})
    origin = origin if origin in ORIGINS else "humain"
    now = _now()
    with get_connection() as conn:
        if not conn.execute("SELECT 1 FROM machines WHERE code=%s", (code,)).fetchone():
            raise ValueError(f"Équipement inconnu : {code}")
        row = conn.execute(
            f"INSERT INTO maintenance_tickets (machine_code, titre, description, symptomes, diagnostic, "
            f"cause_possible, action_recommandee, sources, priorite, statut, origine, cree_le, created_by, "
            f"mis_a_jour_le) VALUES (%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s,%s) RETURNING {_SELECT}",
            (code, fields["title"], fields["description"], fields.get("symptoms", ""), fields.get("diagnosis", ""),
             fields.get("probable_cause", ""), fields.get("recommended_action", ""),
             json.dumps(_clean_sources(sources), ensure_ascii=False), fields["priority"], BROUILLON, origin,
             now, actor["email"], now)).fetchone()
        ticket = _row(row)
        _event(conn, ticket["id"], "create", actor, None, BROUILLON,
               {"agent_ia": "proposition de l'agent IA", "n8n": "alerte reçue de n8n"}.get(origin, ""))
        n8n.enqueue(conn, ticket, "create", None, BROUILLON, actor.get("role"))
        conn.commit()
    _audit("create_ticket", actor, True, f"ticket #{ticket['id']} {code} (brouillon, origine {origin})")
    return ticket


def get_ticket(actor: dict, ticket_id: int) -> dict:
    init_schema()
    _check_actor(actor, AUTHOR_ROLES, "get_ticket")
    with get_connection() as conn:
        ticket = _load(conn, ticket_id)
    if not _can_see(actor, ticket):
        _deny(actor, "get_ticket", f"Accès refusé : ticket #{ticket_id} hors de votre périmètre.")
    return ticket


def list_tickets(actor: dict, status: str | None = None, equipment_id: str | None = None,
                 limit: int = 100) -> list[dict]:
    init_schema()
    _check_actor(actor, AUTHOR_ROLES, "list_tickets")
    sql, params = f"SELECT {_SELECT} FROM maintenance_tickets WHERE 1=1", []
    if equipment_id:
        sql += " AND machine_code=%s"
        params.append(normalize_equipment(equipment_id))
    with get_connection() as conn:
        rows = conn.execute(sql + " ORDER BY id DESC LIMIT %s", (*params, max(1, min(int(limit), 500)))).fetchall()
    tickets = [t for t in map(_row, rows) if _can_see(actor, t)]
    if status:
        tickets = [t for t in tickets if t["status"] == status]
    return tickets


def update_ticket(actor: dict, ticket_id: int, **fields) -> dict:
    """Modifier un BROUILLON (auteur ou responsable)."""
    init_schema()
    _check_actor(actor, AUTHOR_ROLES, "update_ticket")
    clean = _clean_fields(fields, partial=True)
    sources = fields.get("sources")
    with get_connection() as conn:
        ticket = _load(conn, ticket_id, lock=True)
        if ticket["created_by"] != actor["email"] and actor["role"] != "responsable":
            conn.rollback()
            _deny(actor, "update_ticket", "Seul l'auteur (ou un responsable) peut modifier ce brouillon.")
        if ticket["status"] != BROUILLON:
            conn.rollback()
            raise ValueError(f"Ticket #{ticket_id} non modifiable (statut : {ticket['status_label']}).")
        sets, params = [], []
        for key, value in clean.items():
            sets.append(f"{COLUMNS[key]}=%s")
            params.append(value)
        if sources is not None:
            sets.append("sources=%s::jsonb")
            params.append(json.dumps(_clean_sources(sources), ensure_ascii=False))
        if sets:
            sets.append("mis_a_jour_le=%s")
            params.append(_now())
            conn.execute(f"UPDATE maintenance_tickets SET {', '.join(sets)} WHERE id=%s", (*params, ticket["id"]))
            _event(conn, ticket["id"], "update", actor, BROUILLON, BROUILLON, ", ".join(sorted(clean)))
        ticket = _load(conn, ticket["id"])
        conn.commit()
    return ticket


def _transition(actor: dict, ticket_id: int, action: str, allowed_from: tuple[str, ...], target: str,
                comment: str = "", expected_hash: str | None = None, extra_sets: str = "",
                extra_params: tuple = (), check=None) -> dict:
    with get_connection() as conn:
        ticket = _load(conn, ticket_id, lock=True)
        if not _can_see(actor, ticket):
            conn.rollback()
            _deny(actor, action, f"Accès refusé : ticket #{ticket_id} hors de votre périmètre.")
        if check:
            try:
                check(ticket)
            except AuthorizationError as exc:
                conn.rollback()
                _deny(actor, action, str(exc))
        if ticket["status"] not in allowed_from:
            conn.rollback()
            raise ValueError(f"Transition « {action} » impossible depuis le statut {ticket['status_label']}.")
        if expected_hash and expected_hash != ticket["content_hash"]:
            conn.rollback()
            _deny(actor, action, "Le contenu a changé depuis son affichage : rechargez le ticket avant de décider.")
        now = _now()
        conn.execute(f"UPDATE maintenance_tickets SET statut=%s, mis_a_jour_le=%s{extra_sets} WHERE id=%s",
                     (target, now, *extra_params, ticket["id"]))
        before = ticket["status"]
        _event(conn, ticket["id"], action, actor, before, target, comment)
        ticket = _load(conn, ticket["id"])
        n8n.enqueue(conn, ticket, action, before, target, actor.get("role"))
        conn.commit()
    _audit(action, actor, True, f"ticket #{ticket_id} -> {target}")
    return ticket


def submit_ticket(actor: dict, ticket_id: int, comment: str = "") -> dict:
    """BROUILLON -> EN ATTENTE DE VALIDATION (action humaine de l'auteur ou d'un responsable)."""
    init_schema()
    _check_actor(actor, AUTHOR_ROLES, "submit_ticket")
    if actor.get("channel") == n8n.CHANNEL:
        _deny(actor, "submit_ticket", "Une automatisation ne peut pas soumettre un ticket : un humain doit le relire.")

    def _check(t):
        if t["created_by"] != actor["email"] and actor["role"] != "responsable":
            raise AuthorizationError("Seul l'auteur (ou un responsable) peut soumettre ce ticket.")

    return _transition(actor, ticket_id, "submit", (BROUILLON,), EN_ATTENTE, comment,
                       extra_sets=", soumis_par=%s, soumis_le=%s", extra_params=(actor["email"], _now()),
                       check=_check)


def _decide(actor: dict, ticket_id: int, decision: str, comment: str, expected_hash: str | None) -> dict:
    init_schema()
    _check_actor(actor, VALIDATOR_ROLES, f"{decision}_ticket")
    if actor.get("channel") in AUTOMATED_CHANNELS:
        _deny(actor, f"{decision}_ticket", "La validation est réservée à une action humaine explicite.")

    def _check(t):
        if t["created_by"] == actor["email"]:
            raise AuthorizationError("Séparation des tâches : vous ne pouvez pas décider d'un ticket que vous avez "
                                     "créé. Un autre responsable doit le valider.")

    target = VALIDE if decision == "validate" else REFUSE
    if target == REFUSE and len((comment or "").strip()) < 3:
        raise ValueError("Un motif de refus est obligatoire.")
    now = _now()
    return _transition(actor, ticket_id, decision, (EN_ATTENTE,), target, comment or "", expected_hash,
                       extra_sets=", decision_par=%s, decision_le=%s, motif_decision=%s, valide_par=%s, valide_le=%s",
                       extra_params=(actor["email"], now, comment or "",
                                     actor["email"] if target == VALIDE else None, now if target == VALIDE else None),
                       check=_check)


def validate_ticket(actor: dict, ticket_id: int, comment: str = "", expected_hash: str | None = None) -> dict:
    """EN ATTENTE -> VALIDÉ : responsable humain uniquement (jamais l'IA).

    Retourne le ticket et un ``approval_token`` à usage unique, à transmettre à
    l'outil MCP ``create_ticket`` (jamais montré au LLM ni stocké en clair).
    """
    ticket = _decide(actor, ticket_id, "validate", comment, expected_hash)
    return {**ticket, "approval_token": _issue_approval(actor, ticket)}


# ---------------------------------------------------------------------------
# Jeton d'approbation et création de l'ordre de travail (outil MCP create_ticket)
# ---------------------------------------------------------------------------
def _issue_approval(actor: dict, ticket: dict) -> str:
    from src.security.tokens import content_hash as approval_hash, issue_approval_token

    token, claims = issue_approval_token(actor["email"], ticket["id"], ticket["equipment_id"],
                                         ticket["title"], ticket["description"])
    with get_connection() as conn:
        conn.execute("INSERT INTO ticket_approvals (jti, ticket_id, approver_email, content_sha256, issued_at, "
                     "expires_at) VALUES (%s,%s,%s,%s,%s,%s)",
                     (claims["jti"], ticket["id"], actor["email"],
                      approval_hash(ticket["equipment_id"], ticket["title"], ticket["description"]),
                      _now(), claims["exp"]))
        conn.commit()
    _audit("issue_approval", actor, True, f"ticket #{ticket['id']} jti={claims['jti'][:8]}…")
    return token


def reissue_approval(actor: dict, ticket_id: int) -> str:
    """Nouveau jeton pour un ticket VALIDÉ non encore transmis (ex. MCP indisponible au moment de valider)."""
    init_schema()
    _check_actor(actor, VALIDATOR_ROLES, "reissue_approval")
    if actor.get("channel") in AUTOMATED_CHANNELS:
        _deny(actor, "reissue_approval", "L'approbation est réservée à une action humaine explicite.")
    ticket = get_ticket(actor, ticket_id)
    if ticket["status"] != VALIDE:
        raise ValueError(f"Ticket #{ticket_id} non validé : aucune approbation possible.")
    if ticket["decided_by"] != actor["email"]:
        _deny(actor, "reissue_approval", "Seul le responsable qui a validé ce ticket peut renouveler l'approbation.")
    if ticket["work_order"]:
        raise ValueError(f"Ticket #{ticket_id} déjà transmis ({ticket['work_order']}).")
    return _issue_approval(actor, ticket)


def register_approved_ticket(actor: dict, equipment_id: str, title: str, description: str,
                             approval_token: str) -> dict:
    """Créer l'ordre de travail d'un ticket validé, SI ET SEULEMENT SI le jeton est valide.

    Contrôles : signature/audience/expiration, approbateur == appelant (rôle
    responsable), contenu exact, jti émis par le serveur et non consommé
    (verrou FOR UPDATE), ticket au statut VALIDÉ. Rejouer un jeton consommé
    renvoie le même ordre de travail (idempotence).
    """
    from src.security.tokens import TokenError, verify_approval_token

    init_schema()
    _check_actor(actor, VALIDATOR_ROLES, "create_ticket")
    code = normalize_equipment(equipment_id)
    try:
        claims = verify_approval_token(approval_token, actor_email=actor["email"], equipment_id=code,
                                       title=(title or "").strip(), description=(description or "").strip())
    except TokenError as exc:
        _audit("create_ticket", actor, False, str(exc))
        raise
    with get_connection() as conn:
        tok = conn.execute("SELECT ticket_id, approver_email, used_at FROM ticket_approvals WHERE jti=%s FOR UPDATE",
                           (claims["jti"],)).fetchone()
        if not tok or tok[1] != actor["email"] or tok[0] != claims["draft_id"]:
            conn.rollback()
            _audit("create_ticket", actor, False, "jti inconnu")
            raise TokenError("approval_token inconnu du serveur.")
        ticket = _load(conn, tok[0], lock=True)
        if tok[2] is not None or ticket["work_order"]:
            conn.rollback()
            if not ticket["work_order"]:
                raise TokenError("approval_token déjà consommé.")
            _audit("create_ticket", actor, True, f"rejeu idempotent -> {ticket['work_order']}")
            return {"status": "already_created", "idempotent": True, "ticket": ticket}
        if ticket["status"] != VALIDE:
            conn.rollback()
            raise TokenError(f"Ticket #{ticket['id']} non validé (statut : {ticket['status_label']}).")
        now = _now()
        work_order = f"OT-{datetime.now(timezone.utc):%Y}-{ticket['id']:05d}"
        conn.execute("UPDATE maintenance_tickets SET ordre_travail=%s, transmis_le=%s, approval_jti=%s, "
                     "approved_by=%s, approved_at=%s, mis_a_jour_le=%s WHERE id=%s",
                     (work_order, now, claims["jti"], actor["email"], now, now, ticket["id"]))
        conn.execute("UPDATE ticket_approvals SET used_at=%s WHERE jti=%s", (now, claims["jti"]))
        _event(conn, ticket["id"], "create_work_order", actor, VALIDE, VALIDE, f"ordre de travail {work_order}")
        ticket = _load(conn, ticket["id"])
        n8n.enqueue(conn, ticket, "work_order_created", VALIDE, VALIDE, actor.get("role"))
        conn.commit()
    _audit("create_ticket", actor, True, f"{work_order} créé pour le ticket #{ticket['id']}")
    return {"status": "created", "idempotent": False, "ticket": ticket}


def cancel_ticket(actor: dict, ticket_id: int, comment: str = "") -> dict:
    """BROUILLON -> ANNULÉ (abandon d'une proposition par son auteur ou un responsable)."""
    init_schema()
    _check_actor(actor, AUTHOR_ROLES, "cancel_ticket")

    def _check(t):
        if t["created_by"] != actor["email"] and actor["role"] != "responsable":
            raise AuthorizationError("Seul l'auteur (ou un responsable) peut annuler ce brouillon.")

    return _transition(actor, ticket_id, "cancel", (BROUILLON,), ANNULE, comment or "abandon", check=_check)


def refuse_ticket(actor: dict, ticket_id: int, comment: str, expected_hash: str | None = None) -> dict:
    """EN ATTENTE -> REFUSÉ : responsable humain uniquement, motif obligatoire."""
    return _decide(actor, ticket_id, "refuse", comment, expected_hash)


def revise_ticket(actor: dict, ticket_id: int) -> dict:
    """REFUSÉ -> BROUILLON pour correction par son auteur."""
    init_schema()
    _check_actor(actor, AUTHOR_ROLES, "revise_ticket")

    def _check(t):
        if t["created_by"] != actor["email"]:
            raise AuthorizationError("Seul l'auteur peut reprendre un ticket refusé.")

    return _transition(actor, ticket_id, "revise", (REFUSE,), BROUILLON, "reprise après refus", check=_check)


def ticket_events(actor: dict, ticket_id: int) -> list[dict]:
    get_ticket(actor, ticket_id)                    # contrôle d'accès
    with get_connection() as conn:
        rows = conn.execute("SELECT action, actor_email, actor_role, from_status, to_status, comment, created_at "
                            "FROM ticket_events WHERE ticket_id=%s ORDER BY id", (int(ticket_id),)).fetchall()
    keys = ("action", "actor", "role", "from_status", "to_status", "comment", "at")
    return [dict(zip(keys, r)) for r in rows]


# ---------------------------------------------------------------------------
# Interventions (historique) : recherche et enregistrement
# ---------------------------------------------------------------------------
def list_equipment(actor: dict) -> list[dict]:
    init_schema()
    _check_actor(actor, ("lecteur", *AUTHOR_ROLES), "list_equipment")
    with get_connection() as conn:
        rows = conn.execute("SELECT code, nom, zone, criticite FROM machines ORDER BY code").fetchall()
    machines = [dict(zip(("code", "nom", "zone", "criticite"), r)) for r in rows]
    if actor["role"] == "technicien":
        out = []
        for m in machines:
            try:
                check_machine_access(actor, m["code"])
                out.append(m)
            except AuthorizationError:
                pass
        return out
    return machines


def search_interventions(actor: dict, query: str = "", equipment_id: str | None = None,
                         limit: int = 20) -> dict:
    init_schema()
    _check_actor(actor, AUTHOR_ROLES, "search_interventions")
    sql, params = ("SELECT id, machine_code, date_inter, technicien, symptome, action_menee, statut "
                   "FROM interventions WHERE 1=1"), []
    if equipment_id:
        code = normalize_equipment(equipment_id)
        try:
            check_machine_access(actor, code)
        except AuthorizationError as exc:
            _deny(actor, "search_interventions", str(exc))
        sql += " AND machine_code=%s"
        params.append(code)
    words = [w for w in re.findall(r"\w{3,}", query or "")][:6]
    for w in words:
        sql += " AND (symptome ILIKE %s OR action_menee ILIKE %s OR machine_code ILIKE %s)"
        params += [f"%{w}%"] * 3
    with get_connection() as conn:
        rows = conn.execute(sql + " ORDER BY date_inter DESC, id DESC LIMIT %s",
                            (*params, max(1, min(int(limit), 100)))).fetchall()
    keys = ("id", "equipment_id", "date", "technicien", "symptome", "action", "statut")
    items = [dict(zip(keys, r)) for r in rows]
    if actor["role"] == "technicien":
        visible = []
        for it in items:
            try:
                check_machine_access(actor, it["equipment_id"])
                visible.append(it)
            except AuthorizationError:
                pass
        items = visible
    _audit("search_interventions", actor, True, f"q={query!r} eq={equipment_id}: {len(items)}")
    return {"query": query, "equipment_id": equipment_id, "count": len(items), "interventions": items}


def record_intervention(actor: dict, equipment_id: str, date: str, symptom: str, action: str,
                        technician: str = "", status: str = "cloturee") -> dict:
    """Enregistrer une intervention RÉALISÉE (technicien dans son périmètre ou responsable)."""
    init_schema()
    _check_actor(actor, AUTHOR_ROLES, "record_intervention")
    code = normalize_equipment(equipment_id)
    try:
        check_machine_access(actor, code)
    except AuthorizationError as exc:
        _deny(actor, "record_intervention", str(exc))
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date or ""):
        raise ValueError("Date invalide (format AAAA-MM-JJ).")
    if datetime.strptime(date, "%Y-%m-%d").date() > datetime.now(timezone.utc).date():
        raise ValueError("Une intervention enregistrée ne peut pas être datée dans le futur.")
    symptom, action = (symptom or "").strip(), (action or "").strip()
    if len(symptom) < 3 or len(action) < 3 or len(symptom) > 500 or len(action) > 1000:
        raise ValueError("Symptôme (3-500 car.) et action menée (3-1000 car.) obligatoires.")
    status = status if status in ("cloturee", "en_cours") else "cloturee"
    with get_connection() as conn:
        if not conn.execute("SELECT 1 FROM machines WHERE code=%s", (code,)).fetchone():
            raise ValueError(f"Équipement inconnu : {code}")
        row = conn.execute(
            "INSERT INTO interventions (machine_code, date_inter, technicien, symptome, action_menee, statut) "
            "VALUES (%s,%s,%s,%s,%s,%s) RETURNING id",
            (code, date, (technician or actor["email"])[:120], symptom, action, status)).fetchone()
        conn.commit()
    _audit("record_intervention", actor, True, f"intervention #{row[0]} sur {code}")
    return {"status": "recorded", "intervention": {"id": row[0], "equipment_id": code, "date": date,
                                                   "technicien": technician or actor["email"],
                                                   "symptome": symptom, "action": action, "statut": status}}
