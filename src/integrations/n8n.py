"""
Intégration n8n par webhooks signés.

    MaintiDoc -> n8n   chaque transition de ticket est écrite dans la table ``webhook_outbox``, DANS la
                       transaction qui change le ticket (aucun événement perdu ni fantôme), puis envoyée à
                       N8N_WEBHOOK_URL par le répartiteur de l'API, avec reprises espacées.
    n8n -> MaintiDoc   POST /integrations/n8n/alerts crée un ticket au statut BROUILLON. Rien d'autre :
                       n8n ne peut ni soumettre, ni valider, ni refuser. Un humain relit et soumet, puis un
                       responsable humain décide.

Signature (dans les deux sens) : X-MaintiDoc-Signature = "sha256=" + HMAC-SHA256(secret, timestamp + "." + corps)
avec X-MaintiDoc-Timestamp (secondes Unix, tolérance 5 min) et X-MaintiDoc-Event-Id (anti-rejeu).

Variables : N8N_WEBHOOK_URL (vide = envoi désactivé), N8N_WEBHOOK_SECRET (>= 32 caractères),
N8N_ACTOR_EMAIL (compte MaintiDoc au nom duquel les brouillons sont créés ; ses droits s'appliquent).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import re
import threading
import time
import uuid
from urllib.parse import urlsplit

from src.database.connection import get_connection

logger = logging.getLogger("maintidoc.n8n")

TOLERANCE_S = 300
MAX_ATTEMPTS = 6
HTTP_TIMEOUT = 10
LEASE_S = 60                                  # un envoi interrompu redevient disponible après ce délai
CHANNEL = "n8n"
EVENT_ID_RE = re.compile(r"[A-Za-z0-9._:-]{8,100}")
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal", "n8n"}

_schema_lock = threading.Lock()
_schema_ready = False


class SignatureError(PermissionError):
    """Signature absente, invalide ou périmée."""


# ---------------------------------------------------------------------------
# Configuration et signature
# ---------------------------------------------------------------------------
def _secret() -> str:
    value = os.getenv("N8N_WEBHOOK_SECRET", "").strip()
    return value if len(value) >= 32 else ""


def webhook_url() -> str:
    """URL de destination, ou "" si l'envoi n'est pas configuré correctement (HTTPS exigé hors machine locale)."""
    url = os.getenv("N8N_WEBHOOK_URL", "").strip()
    if not url:
        return ""
    parts = urlsplit(url)
    if parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in LOCAL_HOSTS):
        return url
    logger.error("N8N_WEBHOOK_URL refusée : HTTPS est obligatoire en dehors de la machine locale.")
    return ""


def outbound_enabled() -> bool:
    return bool(webhook_url() and _secret())


def sign(body: bytes, timestamp: int | str, secret: str | None = None) -> str:
    key = (secret or _secret()).encode()
    return "sha256=" + hmac.new(key, f"{timestamp}.".encode() + body, hashlib.sha256).hexdigest()


def verify(body: bytes, timestamp: str | None, signature: str | None, now: float | None = None) -> None:
    if not _secret():
        raise SignatureError("Intégration n8n non configurée (N8N_WEBHOOK_SECRET, 32 caractères minimum).")
    if not timestamp or not re.fullmatch(r"\d{9,12}", timestamp) or not signature:
        raise SignatureError("Signature du webhook absente.")
    if abs((now or time.time()) - int(timestamp)) > TOLERANCE_S:
        raise SignatureError("Horodatage du webhook périmé.")
    if not hmac.compare_digest(sign(body, timestamp).encode(), signature.encode("utf-8", "replace")):
        raise SignatureError("Signature du webhook invalide.")


# ---------------------------------------------------------------------------
# Stockage
# ---------------------------------------------------------------------------
def init_schema() -> None:
    """Migration additive et idempotente."""
    global _schema_ready
    if _schema_ready:
        return
    with _schema_lock:
        if _schema_ready:
            return
        with get_connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS webhook_outbox (
                    event_id     TEXT PRIMARY KEY,
                    ticket_id    INTEGER NOT NULL,
                    event_type   TEXT NOT NULL,
                    payload      JSONB NOT NULL,
                    status       TEXT NOT NULL DEFAULT 'pending',
                    attempts     INTEGER NOT NULL DEFAULT 0,
                    next_attempt BIGINT NOT NULL,
                    last_error   TEXT,
                    created_at   BIGINT NOT NULL,
                    delivered_at BIGINT
                )""")
            conn.execute("CREATE INDEX IF NOT EXISTS webhook_outbox_due ON webhook_outbox (status, next_attempt)")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS webhook_inbox (
                    event_id    TEXT PRIMARY KEY,
                    body_sha256 TEXT NOT NULL,
                    ticket_id   INTEGER,
                    received_at BIGINT NOT NULL
                )""")
            conn.commit()
        _schema_ready = True


# ---------------------------------------------------------------------------
# MaintiDoc -> n8n
# ---------------------------------------------------------------------------
def enqueue(conn, ticket: dict, action: str, before: str | None, after: str | None, actor_role: str | None) -> None:
    """Écrire l'événement dans la transaction du ticket. Sans effet si l'envoi n'est pas configuré.

    Aucune adresse e-mail ni jeton n'est transmis : n8n reçoit le rôle, jamais l'identité.
    """
    if not outbound_enabled():
        return
    event_id, now = str(uuid.uuid4()), int(time.time())
    payload = {
        "event_id": event_id, "type": f"ticket.{action}", "occurred_at": now,
        "ticket": {"id": ticket["id"], "equipment_id": ticket["equipment_id"], "title": ticket["title"],
                   "priority": ticket["priority"], "status": after, "previous_status": before,
                   "origin": ticket["origin"], "work_order": ticket.get("work_order")},
        "actor_role": actor_role, "human_validation_required": after == "en_attente_validation"}
    conn.execute("INSERT INTO webhook_outbox (event_id, ticket_id, event_type, payload, next_attempt, created_at) "
                 "VALUES (%s,%s,%s,%s::jsonb,%s,%s)",
                 (event_id, ticket["id"], payload["type"], json.dumps(payload, ensure_ascii=False), now, now))


def _claim() -> tuple[str, dict, int] | None:
    """Réserver un événement dû. Le bail évite un double envoi entre processus et survit à un arrêt brutal."""
    now = int(time.time())
    with get_connection() as conn:
        row = conn.execute(
            "UPDATE webhook_outbox SET attempts = attempts + 1, next_attempt = %s WHERE event_id = ("
            "  SELECT event_id FROM webhook_outbox WHERE status = 'pending' AND next_attempt <= %s"
            "  ORDER BY created_at LIMIT 1 FOR UPDATE SKIP LOCKED) RETURNING event_id, payload, attempts",
            (now + LEASE_S, now)).fetchone()
        conn.commit()
    return row


def deliver_pending(limit: int = 20, post=None) -> dict:
    """Envoyer les événements dus. Retourne le nombre de livrés, reportés et abandonnés."""
    out = {"delivered": 0, "retried": 0, "failed": 0}
    if not outbound_enabled():
        return out
    init_schema()
    if post is None:
        import requests

        post = requests.post
    for _ in range(limit):
        claimed = _claim()
        if not claimed:
            break
        event_id, payload, attempts = claimed
        body, ts = json.dumps(payload, ensure_ascii=False).encode(), int(time.time())
        error = None
        try:
            r = post(webhook_url(), data=body, timeout=HTTP_TIMEOUT, allow_redirects=False, headers={
                "Content-Type": "application/json", "X-MaintiDoc-Event-Id": event_id,
                "X-MaintiDoc-Timestamp": str(ts), "X-MaintiDoc-Signature": sign(body, ts)})
            if not 200 <= r.status_code < 300:
                error = f"HTTP {r.status_code}"
        except Exception as exc:
            error = exc.__class__.__name__
        with get_connection() as conn:
            if error is None:
                conn.execute("UPDATE webhook_outbox SET status='delivered', delivered_at=%s, last_error=NULL "
                             "WHERE event_id=%s", (int(time.time()), event_id))
                out["delivered"] += 1
            elif attempts >= MAX_ATTEMPTS:
                conn.execute("UPDATE webhook_outbox SET status='failed', last_error=%s WHERE event_id=%s",
                             (error, event_id))
                out["failed"] += 1
                logger.error("Événement %s abandonné après %d essais : %s", event_id, attempts, error)
            else:
                conn.execute("UPDATE webhook_outbox SET next_attempt=%s, last_error=%s WHERE event_id=%s",
                             (int(time.time()) + 10 * 2 ** attempts, error, event_id))
                out["retried"] += 1
            conn.commit()
    return out


def start_dispatcher(stop: threading.Event, interval: float = 5.0) -> threading.Thread | None:
    """Répartiteur en arrière-plan, lancé par l'API. Une panne de n8n n'affecte jamais les tickets."""
    if not outbound_enabled():
        return None

    def loop():
        while not stop.is_set():
            try:
                deliver_pending()
            except Exception as exc:
                logger.warning("Répartiteur n8n : %s", exc.__class__.__name__)
            stop.wait(interval)

    t = threading.Thread(target=loop, name="n8n-dispatcher", daemon=True)
    t.start()
    return t


def health() -> dict:
    out = {"outbound": outbound_enabled(), "inbound": bool(_secret() and os.getenv("N8N_ACTOR_EMAIL", "").strip())}
    if out["outbound"]:
        init_schema()
        with get_connection() as conn:
            out["outbox"] = dict(conn.execute("SELECT status, count(*) FROM webhook_outbox GROUP BY 1").fetchall())
    return out


# ---------------------------------------------------------------------------
# n8n -> MaintiDoc
# ---------------------------------------------------------------------------
def receive_alert(event_id: str, body: bytes, alert: dict) -> dict:
    """Créer un BROUILLON à partir d'une alerte signée (signature déjà vérifiée). Idempotent par event_id."""
    from src.database.models import get_user_by_email
    from src.maintenance import tickets
    from src.security.permissions import AuthorizationError

    if not EVENT_ID_RE.fullmatch(event_id or ""):
        raise ValueError("X-MaintiDoc-Event-Id absent ou invalide.")
    user = get_user_by_email(os.getenv("N8N_ACTOR_EMAIL", "").strip())
    if not user or not user.get("is_active", True):
        raise AuthorizationError("Compte de service n8n absent ou désactivé (N8N_ACTOR_EMAIL).")
    init_schema()
    digest = hashlib.sha256(body).hexdigest()
    with get_connection() as conn:
        # La ligne insérée reste verrouillée jusqu'au commit : deux livraisons simultanées ne créent qu'un brouillon.
        new = conn.execute("INSERT INTO webhook_inbox (event_id, body_sha256, received_at) VALUES (%s,%s,%s) "
                           "ON CONFLICT (event_id) DO NOTHING RETURNING event_id",
                           (event_id, digest, int(time.time()))).fetchone()
        if not new:
            sha, ticket_id = conn.execute("SELECT body_sha256, ticket_id FROM webhook_inbox WHERE event_id=%s",
                                          (event_id,)).fetchone()
            if sha != digest:
                raise ValueError("Rejeu impossible : identifiant d'événement déjà utilisé pour un autre contenu.")
            return {"ticket_id": ticket_id, "status": tickets.BROUILLON, "duplicate": True}
        ticket = tickets.create_ticket({**user, "channel": CHANNEL}, alert["equipment_id"], title=alert["title"],
                                       description=alert["description"], symptoms=alert.get("symptoms", ""),
                                       priority=alert.get("priority", "moyenne"), origin="n8n")
        conn.execute("UPDATE webhook_inbox SET ticket_id=%s WHERE event_id=%s", (ticket["id"], event_id))
        conn.commit()
    return {"ticket_id": ticket["id"], "status": ticket["status"], "duplicate": False}
