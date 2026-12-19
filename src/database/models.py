"""Modèles et opérations PostgreSQL pour la gestion de maintenance (Étape 3).

Tables gérées dans PostgreSQL :
    - machines             équipements industriels référencés
    - interventions        historique des interventions passées
    - maintenance_tickets  tickets préparés (status='draft' puis 'confirmed'
                           uniquement après validation humaine explicite)
    - users                comptes utilisateurs (authentification, rôles,
                           mots de passe hashés Argon2id)
"""

from datetime import datetime, timezone

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError

from src.database.connection import get_connection

# Rôles applicatifs autorisés
ROLE_TECHNICIEN = "technicien"
ROLE_RESPONSABLE = "responsable"
ROLE_LECTEUR = "lecteur"  # lecture seule des documents publics (ajout V2)
VALID_ROLES = (ROLE_LECTEUR, ROLE_TECHNICIEN, ROLE_RESPONSABLE)

_ph = PasswordHasher()


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _validate_email(email: str) -> str:
    email = (email or "").strip().lower()
    if not email or "@" not in email or "." not in email.split("@")[-1]:
        raise ValueError("Adresse e-mail invalide.")
    return email


def _validate_role(role: str) -> str:
    role = (role or "").strip().lower()
    if role not in VALID_ROLES:
        raise ValueError(f"Rôle invalide : {role!r} (attendu : {VALID_ROLES}).")
    return role


def _validate_password(password: str) -> str:
    if not password or len(password) < 8:
        raise ValueError("Le mot de passe doit contenir au moins 8 caractères.")
    return password


def init_auth_tables() -> None:
    """Créer la table des utilisateurs si elle n'existe pas.

    Ne modifie aucune table existante. Contraintes : email unique, rôle
    restreint aux valeurs autorisées, mot de passe hashé (jamais en clair).
    """
    with get_connection() as conn:
        conn.autocommit = True
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id            SERIAL PRIMARY KEY,
                email         TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role          TEXT NOT NULL
                    CHECK (role IN ('technicien', 'responsable')),
                created_at    TEXT NOT NULL,
                is_active     BOOLEAN NOT NULL DEFAULT TRUE
            )
        """)


def create_user(email: str, password: str, role: str = ROLE_TECHNICIEN) -> dict:
    """Créer un nouvel utilisateur.

    Le mot de passe est hashé avec Argon2id avant stockage. Jamais en clair.
    Rejette si l'email existe déjà ou si le rôle est invalide.
    """
    email = _validate_email(email)
    password = _validate_password(password)
    role = _validate_role(role)
    init_auth_tables()
    password_hash = _ph.hash(password)
    now = _now_utc()
    with get_connection() as conn:
        conn.autocommit = True
        try:
            row = conn.execute(
                """INSERT INTO users
                   (email, password_hash, role, created_at, is_active)
                   VALUES (%s, %s, %s, %s, TRUE)
                   RETURNING id, email, role, created_at, is_active""",
                (email, password_hash, role, now),
            ).fetchone()
        except Exception as exc:
            if "unique" in str(exc).lower() or "duplicate" in str(exc).lower():
                raise ValueError(f"Un utilisateur existe déjà avec cet e-mail : {email}")
            raise
    return {
        "id": row[0],
        "email": row[1],
        "role": row[2],
        "created_at": row[3],
        "is_active": row[4],
    }


def verify_password(email: str, password: str) -> bool:
    """Vérifier un mot de passe contre le hash stocké (Argon2id).

    Retourne True si l'utilisateur existe, est actif et le mot de passe correspond.
    """
    email = _validate_email(email)
    password = _validate_password(password)
    init_auth_tables()
    with get_connection() as conn:
        conn.autocommit = True
        row = conn.execute(
            "SELECT password_hash FROM users WHERE email = %s AND is_active = TRUE",
            (email,),
        ).fetchone()
    if not row:
        return False
    try:
        _ph.verify(row[0], password)
        return True
    except VerifyMismatchError:
        return False


def get_user_by_email(email: str) -> dict | None:
    """Retourner les informations publiques d'un utilisateur (sans le hash)."""
    email = _validate_email(email)
    init_auth_tables()
    with get_connection() as conn:
        conn.autocommit = True
        row = conn.execute(
            """SELECT id, email, role, created_at, is_active
               FROM users WHERE email = %s""",
            (email,),
        ).fetchone()
    if not row:
        return None
    return {
        "id": row[0],
        "email": row[1],
        "role": row[2],
        "created_at": row[3],
        "is_active": row[4],
    }


def get_user_role(email: str) -> str | None:
    """Retourner le rôle d'un utilisateur, ou None s'il n'existe pas."""
    user = get_user_by_email(email)
    return user["role"] if user else None


def delete_user(email: str) -> bool:
    """Supprimer un utilisateur par e-mail (nettoyage de tests uniquement)."""
    email = _validate_email(email)
    init_auth_tables()
    with get_connection() as conn:
        conn.autocommit = True
        cur = conn.execute("DELETE FROM users WHERE email = %s", (email,))
        return cur.rowcount > 0


# ----------------------------------------------------------------------------
# Modèles et opérations de maintenance (existants, inchangés)
# ----------------------------------------------------------------------------

def init_maintenance_tables() -> None:
    """Créer les tables de maintenance si elles n'existent pas et initialiser des exemples."""
    with get_connection() as conn:
        conn.autocommit = True
        conn.execute("""
            CREATE TABLE IF NOT EXISTS machines (
                code        TEXT PRIMARY KEY,
                nom         TEXT NOT NULL,
                zone        TEXT NOT NULL,
                criticite   TEXT NOT NULL DEFAULT 'normale'
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS interventions (
                id            SERIAL PRIMARY KEY,
                machine_code  TEXT NOT NULL REFERENCES machines(code),
                date_inter    TEXT NOT NULL,
                technicien    TEXT NOT NULL,
                symptome      TEXT NOT NULL,
                action_menee  TEXT NOT NULL,
                statut        TEXT NOT NULL DEFAULT 'cloturee'
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS maintenance_tickets (
                id            SERIAL PRIMARY KEY,
                machine_code  TEXT NOT NULL REFERENCES machines(code),
                titre         TEXT NOT NULL,
                description   TEXT NOT NULL,
                priorite      TEXT NOT NULL DEFAULT 'moyenne',
                statut        TEXT NOT NULL DEFAULT 'draft',
                cree_le       TEXT NOT NULL,
                valide_par    TEXT,
                valide_le     TEXT
            )
        """)

        # Données initiales d'exemple uniquement si la table machines est vide
        count = conn.execute("SELECT count(*) FROM machines").fetchone()[0]
        if count == 0:
            with conn.cursor() as cur:
                cur.executemany(
                    "INSERT INTO machines (code, nom, zone, criticite) VALUES (%s, %s, %s, %s)",
                    [
                        ("PMP-101", "Pompe hydraulique principale", "Atelier A — Ligne 1", "haute"),
                        ("CMP-204", "Compresseur d'air industriel", "Atelier B — Utilités", "haute"),
                        ("CNV-305", "Convoyeur à bande automatisé", "Zone Conditionnement", "normale"),
                    ],
                )
                cur.executemany(
                    """INSERT INTO interventions
                       (machine_code, date_inter, technicien, symptome, action_menee, statut)
                       VALUES (%s, %s, %s, %s, %s, %s)""",
                    [
                        ("PMP-101", "2026-10-12", "A. Benali",
                         "Voyant orange pression huile + vibration anormale",
                         "Remplacement du joint d'étanchéité et purge du circuit", "cloturee"),
                        ("CMP-204", "2026-11-03", "S. El Idrissi",
                         "Surchauffe étage 2 (> 95 °C)",
                         "Nettoyage de l'échangeur thermique et contrôle thermostat", "cloturee"),
                        ("CNV-305", "2026-11-20", "M. Tazi",
                         "Défaut capteur optique fin de course",
                         "Réalignement du réflecteur et nettoyage lentille", "cloturee"),
                    ],
                )


def list_machines(query: str = "") -> list[dict]:
    """Lister les machines enregistrées (avec filtre optionnel)."""
    init_maintenance_tables()
    with get_connection() as conn:
        if query.strip():
            like = f"%{query.strip()}%"
            rows = conn.execute(
                "SELECT code, nom, zone, criticite FROM machines "
                "WHERE code ILIKE %s OR nom ILIKE %s OR zone ILIKE %s ORDER BY code",
                (like, like, like),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT code, nom, zone, criticite FROM machines ORDER BY code"
            ).fetchall()
    return [{"code": r[0], "nom": r[1], "zone": r[2], "criticite": r[3]} for r in rows]


def list_interventions(machine_code: str = "", limit: int = 10) -> list[dict]:
    """Consulter l'historique des interventions en PostgreSQL."""
    init_maintenance_tables()
    limit = max(1, min(int(limit), 50))
    with get_connection() as conn:
        if machine_code.strip():
            rows = conn.execute(
                """SELECT id, machine_code, date_inter, technicien, symptome, action_menee, statut
                   FROM interventions WHERE machine_code ILIKE %s
                   ORDER BY date_inter DESC, id DESC LIMIT %s""",
                (machine_code.strip(), limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT id, machine_code, date_inter, technicien, symptome, action_menee, statut
                   FROM interventions ORDER BY date_inter DESC, id DESC LIMIT %s""",
                (limit,),
            ).fetchall()
    return [
        {
            "id": r[0], "machine_code": r[1], "date": r[2],
            "technicien": r[3], "symptome": r[4], "action": r[5], "statut": r[6],
        }
        for r in rows
    ]


def _resolve_actor(actor: dict | None) -> dict:
    """Retourner l'acteur effectif d'une opération ticket.

    - actor fourni (serveur MCP) : utilisateur déjà résolu et vérifié
      côté serveur (existe en base, actif). Son rôle est revalidé ici.
    - actor=None (application Streamlit) : contexte authentifié de session.
    """
    from src.security.permissions import AuthorizationError, get_auth_context

    if actor is None:
        return get_auth_context()
    if not actor.get("is_active", False) or actor.get("role") not in VALID_ROLES:
        raise AuthorizationError(
            "Accès refusé : acteur MCP invalide, désactivé ou rôle inconnu."
        )
    return actor


def create_ticket_draft(
    machine_code: str,
    titre: str,
    description: str,
    priorite: str = "moyenne",
    actor: dict | None = None,
) -> dict:
    """Préparer un brouillon de ticket (statut='draft').

    L'identité du créateur provient exclusivement du contexte authentifié
    (session Streamlit). Aucun paramètre libre n'est accepté pour l'identité.

    Ne valide jamais le ticket automatiquement : une validation humaine
    explicite est obligatoire via confirm_ticket().
    """
    # Import paresseux pour éviter le cycle d'imports models -> permissions -> auth -> models
    from src.security.permissions import (
        AuthorizationError,
        check_machine_access,
        log_access,
    )

    user = _resolve_actor(actor)
    priorite = priorite.lower() if priorite.lower() in ("basse", "moyenne", "haute", "critique") else "moyenne"
    check_machine_access(user, machine_code)
    now = _now_utc()
    with get_connection() as conn:
        conn.autocommit = True
        exists = conn.execute(
            "SELECT code FROM machines WHERE code = %s", (machine_code.strip().upper(),)
        ).fetchone()
        if not exists:
            log_access(
                "create_ticket_draft", user["email"], user["role"], False,
                f"machine inconnue {machine_code}",
            )
            raise ValueError(f"Machine inconnue : {machine_code}")
        row = conn.execute(
            """INSERT INTO maintenance_tickets
               (machine_code, titre, description, priorite, statut, cree_le)
               VALUES (%s, %s, %s, %s, 'draft', %s)
               RETURNING id, machine_code, titre, description, priorite, statut, cree_le""",
            (exists[0], titre.strip(), description.strip(), priorite, now),
        ).fetchone()
    log_access(
        "create_ticket_draft", user["email"], user["role"], True,
        f"machine {machine_code}, ticket #{row[0]}",
    )
    return {
        "id": row[0], "machine_code": row[1], "titre": row[2],
        "description": row[3], "priorite": row[4], "statut": row[5], "cree_le": row[6],
    }


def confirm_ticket(ticket_id: int, actor: dict | None = None) -> dict:
    """Valider humainement un brouillon de ticket (draft -> confirmed).

    Le validateur est l'utilisateur actuellement authentifié dans la session
    Streamlit. Aucun paramètre libre n'est accepté pour l'identité du
    validateur (exigence A.3 : l'identité provient du contexte authentifié).
    Seuls les utilisateurs avec le rôle 'responsable' peuvent confirmer.
    """
    from src.security.permissions import (
        AuthorizationError,
        get_auth_context,
        require_role,
        log_access,
    )

    if actor is None:
        user = get_auth_context()
        require_role("responsable")
    else:
        user = _resolve_actor(actor)
        if user.get("role") != ROLE_RESPONSABLE:
            raise AuthorizationError(
                "Accès refusé : seul un responsable peut confirmer un ticket."
            )

    validator_email = user["email"]
    init_maintenance_tables()
    now = _now_utc()
    with get_connection() as conn:
        conn.autocommit = True
        row = conn.execute(
            """UPDATE maintenance_tickets
               SET statut = 'confirmed', valide_par = %s, valide_le = %s
               WHERE id = %s
               RETURNING id, machine_code, titre, priorite, statut, valide_par, valide_le""",
            (validator_email.strip(), now, int(ticket_id)),
        ).fetchone()
        if not row:
            log_access(
                "confirm_ticket", user["email"], user["role"], False,
                f"ticket #{ticket_id} introuvable",
            )
            raise ValueError(f"Ticket #{ticket_id} introuvable.")
    log_access(
        "confirm_ticket", user["email"], user["role"], True,
        f"ticket #{ticket_id} confirmé",
    )
    return {
        "id": row[0], "machine_code": row[1], "titre": row[2],
        "priorite": row[3], "statut": row[4], "valide_par": row[5], "valide_le": row[6],
    }


def list_tickets(actor: dict | None = None) -> list[dict]:
    """Lister les tickets (brouillons en attente de validation et validés).

    Le filtrage dépend du rôle de l'utilisateur authentifié :
    - technicien : ses propres tickets uniquement.
    - responsable : tous les tickets.
    """
    user = _resolve_actor(actor)
    init_maintenance_tables()
    with get_connection() as conn:
        conn.autocommit = True
        if user.get("role") == "responsable":
            rows = conn.execute(
                """SELECT id, machine_code, titre, description, priorite, statut,
                          cree_le, valide_par, valide_le
                     FROM maintenance_tickets ORDER BY id DESC"""
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT id, machine_code, titre, description, priorite, statut,
                          cree_le, valide_par, valide_le
                     FROM maintenance_tickets
                     WHERE valide_par = %s OR id IN (
                         SELECT id FROM maintenance_tickets WHERE statut = 'draft'
                     )
                     ORDER BY id DESC""",
                (user["email"],),
            ).fetchall()
    return [
        {
            "id": r[0], "machine_code": r[1], "titre": r[2], "description": r[3],
            "priorite": r[4], "statut": r[5], "cree_le": r[6],
            "valide_par": r[7], "valide_le": r[8],
        }
        for r in rows
    ]
