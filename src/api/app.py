"""
Backend FastAPI MaintiDoc (Étapes 1 et 4 — L1.4, L4.2).

Toutes les permissions sont vérifiées CÔTÉ SERVEUR : l'identité provient d'une
session (JWT + table api_sessions) ou, pour le bot, du secret de service +
compte Telegram lié. Les clients (Web, Streamlit, Telegram) ne transmettent
jamais d'identité ni de rôle eux-mêmes.

Base documentaire : PGVector (table maintidoc_clip_vit_b32), la même que Streamlit
et l'agent LangGraph. Historique et brouillons via le serveur MCP.

Démarrage : uvicorn src.api.app:app --host 0.0.0.0 --port 8000
Docker : http://localhost:8002 — Swagger : http://localhost:8002/docs
"""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
import logging
import re
import threading
import time
import uuid
from collections import defaultdict, deque
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, ValidationError

from src.api import auth
from src.config import DATA_DIR
from src.integrations import n8n
from src.maintenance import service, tickets
from src.security.permissions import AuthorizationError, log_access
from src.security.tokens import TokenError

logger = logging.getLogger("maintidoc.api")
WHATSAPP_ID = re.compile(r"\d{6,15}")              # numéro international sans « + » (identifiant wa_id)


@asynccontextmanager
async def lifespan(_app):
    auth.init_tables()          # migrations additives et idempotentes
    tickets.init_schema()
    from src.retrieval import hybrid

    hybrid.warm_up()
    stop = threading.Event()
    n8n.start_dispatcher(stop)  # sans effet si N8N_WEBHOOK_URL n'est pas configurée
    yield
    stop.set()


app = FastAPI(lifespan=lifespan, title="MaintiDoc API", version="2.0.0",
              description="Assistant documentaire multimodal et agentique pour la maintenance industrielle. "
                          "Aucun pilotage d'équipement ; tout ticket suit le workflow BROUILLON → EN ATTENTE DE "
                          "VALIDATION → VALIDÉ/REFUSÉ, la décision étant réservée à un responsable humain.")
bearer = HTTPBearer(auto_error=False)
UPLOAD_DIR = DATA_DIR / "queries" / "uploads"
MAX_UPLOAD = 8 * 1024 * 1024
RATE_LIMIT = (30, 60)            # 30 requêtes coûteuses / 60 s / utilisateur
_calls: dict[str, deque] = defaultdict(deque)



@app.exception_handler(Exception)
async def _unhandled(request: Request, exc: Exception):
    err = uuid.uuid4().hex[:8]
    logger.exception("Erreur %s sur %s", err, request.url.path)
    return JSONResponse(status_code=500, content={"detail": f"Erreur interne (référence {err})."})


# ---------------------------------------------------------------------------
# Identité
# ---------------------------------------------------------------------------
def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
                 x_bot_token: str | None = Header(None), x_telegram_user_id: int | None = Header(None),
                 x_whatsapp_user_id: str | None = Header(None)) -> dict:
    if x_bot_token is not None:
        if not auth.bot_token_valid(x_bot_token) or (x_telegram_user_id is None) == (x_whatsapp_user_id is None):
            raise HTTPException(401, "Jeton de service du bot invalide.")
        if x_whatsapp_user_id is not None:
            if not WHATSAPP_ID.fullmatch(x_whatsapp_user_id):
                raise HTTPException(401, "Identifiant WhatsApp invalide.")
            user = auth.user_from_whatsapp(x_whatsapp_user_id)
            if not user:
                raise HTTPException(403, "Compte WhatsApp non lié à un compte MaintiDoc autorisé (/start <code>).")
            return {**user, "channel": "whatsapp"}
        user = auth.user_from_telegram(x_telegram_user_id)
        if not user:
            raise HTTPException(403, "Compte Telegram non lié à un compte MaintiDoc autorisé (/start <code>).")
        return {**user, "channel": "telegram"}
    if credentials is None:
        raise HTTPException(401, "Authentification requise.", headers={"WWW-Authenticate": "Bearer"})
    user = auth.user_from_token(credentials.credentials)
    if not user:
        raise HTTPException(401, "Session invalide, expirée ou révoquée.", headers={"WWW-Authenticate": "Bearer"})
    return {**user, "channel": "web"}


def rate_limited(user: dict = Depends(current_user)) -> dict:
    q, now = _calls[user["email"]], time.time()
    while q and q[0] < now - RATE_LIMIT[1]:
        q.popleft()
    if len(q) >= RATE_LIMIT[0]:
        raise HTTPException(429, "Trop de requêtes, réessayez dans une minute.")
    q.append(now)
    return user


def _forbidden(exc: Exception) -> HTTPException:
    return HTTPException(403, str(exc))


# ---------------------------------------------------------------------------
# Schémas
# ---------------------------------------------------------------------------
class LoginIn(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(max_length=256)


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class SearchIn(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    k: int = Field(6, ge=1, le=15)


class TicketIn(BaseModel):
    equipment_id: str = Field(pattern=r"^[A-Za-z]{2,5}-\d{2,5}$")
    title: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=3, max_length=2000)
    symptoms: str = Field("", max_length=1000)
    diagnosis: str = Field("", max_length=1500)
    probable_cause: str = Field("", max_length=1000)
    recommended_action: str = Field("", max_length=1500)
    priority: Literal["basse", "moyenne", "haute", "critique"] = "moyenne"
    sources: list[dict] = Field(default_factory=list, max_length=12)


class TicketPatch(BaseModel):
    title: str | None = Field(None, min_length=3, max_length=120)
    description: str | None = Field(None, min_length=3, max_length=2000)
    symptoms: str | None = Field(None, max_length=1000)
    diagnosis: str | None = Field(None, max_length=1500)
    probable_cause: str | None = Field(None, max_length=1000)
    recommended_action: str | None = Field(None, max_length=1500)
    priority: Literal["basse", "moyenne", "haute", "critique"] | None = None


class DecisionIn(BaseModel):
    comment: str = Field("", max_length=500)
    content_hash: str | None = Field(None, min_length=64, max_length=64,
                                     description="Empreinte du contenu affiché au validateur")


class InterventionIn(BaseModel):
    equipment_id: str = Field(pattern=r"^[A-Za-z]{2,5}-\d{2,5}$")
    date: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    symptom: str = Field(min_length=3, max_length=500)
    action: str = Field(min_length=3, max_length=1000)
    technician: str = Field("", max_length=120)
    status: Literal["cloturee", "en_cours"] = "cloturee"


class AlertIn(BaseModel):
    """Alerte de maintenance envoyée par n8n (supervision, formulaire, e-mail…)."""
    model_config = {"extra": "forbid"}

    equipment_id: str = Field(pattern=r"^[A-Za-z]{2,5}-\d{2,5}$")
    title: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=3, max_length=2000)
    symptoms: str = Field("", max_length=1000)
    priority: Literal["basse", "moyenne", "haute", "critique"] = "moyenne"


class LinkIn(BaseModel):
    code: str = Field(min_length=8, max_length=20)
    telegram_user_id: int | None = None
    whatsapp_user_id: str | None = Field(None, pattern=r"^\d{6,15}$")


# ---------------------------------------------------------------------------
# Authentification et sessions
# ---------------------------------------------------------------------------
@app.post("/auth/login", tags=["auth"])
def login(body: LoginIn):
    user = auth.authenticate_user(body.email, body.password)
    if not user:
        log_access("login", body.email.strip().lower()[:254], None, False, "identifiants invalides")
        raise HTTPException(401, "Identifiants invalides.")
    token, ttl = auth.create_session(user)
    log_access("login", user["email"], user["role"], True, "session web créée")
    return {"access_token": token, "token_type": "bearer", "expires_in": ttl,
            "user": {"email": user["email"], "role": user["role"]}}


@app.post("/auth/logout", tags=["auth"])
def logout(user: dict = Depends(current_user)):
    if user.get("session_jti"):
        auth.revoke_session(user["session_jti"])
    return {"ok": True}


@app.get("/auth/me", tags=["auth"])
def me(user: dict = Depends(current_user)):
    return {"email": user["email"], "role": user["role"], "channel": user["channel"]}


@app.post("/auth/telegram/link-code", tags=["auth"])
def telegram_link_code(user: dict = Depends(current_user)):
    """Code à usage unique (10 min) à saisir dans Telegram : /start <code>."""
    code, ttl = auth.create_link_code(user)
    return {"code": code, "expires_in": ttl, "instructions": f"Dans WhatsApp, envoyez au bot MaintiDoc : /start {code}"}


@app.post("/bot/link", tags=["bot"])
def bot_link(body: LinkIn, x_bot_token: str | None = Header(None)):
    if not auth.bot_token_valid(x_bot_token):
        raise HTTPException(401, "Jeton de service du bot invalide.")
    if (body.telegram_user_id is None) == (body.whatsapp_user_id is None):
        raise HTTPException(422, "Indiquer un seul compte de messagerie (Telegram ou WhatsApp).")
    user = auth.consume_link_code(body.code, body.telegram_user_id, body.whatsapp_user_id)
    if not user:
        raise HTTPException(400, "Code de liaison invalide, expiré ou déjà utilisé.")
    if body.whatsapp_user_id:      # numéro de téléphone : seuls les 4 derniers chiffres vont au journal
        log_access("whatsapp_link", user["email"], user["role"], True, f"whatsapp=…{body.whatsapp_user_id[-4:]}")
    else:
        log_access("telegram_link", user["email"], user["role"], True, f"telegram_user_id={body.telegram_user_id}")
    return {"linked": True, "email": user["email"], "role": user["role"]}


@app.post("/bot/unlink", tags=["bot"])
def bot_unlink(user: dict = Depends(current_user), x_telegram_user_id: int | None = Header(None),
               x_whatsapp_user_id: str | None = Header(None)):
    if user["channel"] == "whatsapp" and x_whatsapp_user_id:
        auth.unlink_whatsapp(x_whatsapp_user_id)
        return {"unlinked": True}
    if user["channel"] != "telegram" or x_telegram_user_id is None:
        raise HTTPException(400, "Réservé au bot.")
    auth.unlink_telegram(x_telegram_user_id)
    return {"unlinked": True}


# ---------------------------------------------------------------------------
# Santé
# ---------------------------------------------------------------------------
@app.get("/health", tags=["système"])
def health():
    """Contrôles réels : PostgreSQL, index PGVector du corpus actif, modèles Ollama, outils MCP, Qdrant/BGE-M3."""
    checks: dict = {}
    try:
        from src.database.connection import get_connection

        with get_connection() as c:
            c.execute("SELECT 1")
        checks["postgres"] = "ok"
    except Exception as exc:
        checks["postgres"] = f"erreur: {exc.__class__.__name__}"
    try:
        from src.retrieval.hybrid import index_stats

        checks["pgvector"] = index_stats()
    except Exception as exc:
        checks["pgvector"] = f"erreur: {exc.__class__.__name__}"
    try:
        import requests

        from src.config import LLM_MODEL, OLLAMA_BASE_URL, VLM_MODEL

        names = {m["name"] for m in requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5).json().get("models", [])}
        checks["ollama"] = {"url": OLLAMA_BASE_URL, LLM_MODEL: LLM_MODEL in names, VLM_MODEL: VLM_MODEL in names}
    except Exception as exc:
        checks["ollama"] = f"indisponible: {exc.__class__.__name__}"
    try:
        from src.mcp import client as mcp

        checks["mcp"] = {"url": mcp.MCP_URL, "tools": sorted(t["name"] for t in mcp.list_tools())}
    except Exception as exc:
        checks["mcp"] = f"indisponible: {exc.__class__.__name__}"
    try:
        from src.vectorstore import qdrant_bge

        checks["qdrant_bge_m3"] = qdrant_bge.health()      # 3e liste RRF, optionnelle (HYBRID_QDRANT)
    except Exception as exc:
        checks["qdrant_bge_m3"] = f"indisponible: {exc.__class__.__name__}"
    try:
        checks["n8n"] = n8n.health()
    except Exception as exc:
        checks["n8n"] = f"indisponible: {exc.__class__.__name__}"
    ok = (checks["postgres"] == "ok" and isinstance(checks["pgvector"], dict)
          and checks["pgvector"].get("total_elements", 0) > 0)
    return {"status": "ok" if ok else "degraded", "checks": checks}


@app.get("/documents", tags=["documents"])
def documents(user: dict = Depends(current_user)):
    """Corpus actif (3 manuels vérifiés) et nombre de fragments indexés dans PGVector."""
    from src.corpus import load_active_documents
    from src.retrieval.hybrid import index_stats

    keys = ("document_id", "title", "manufacturer", "equipment_family", "version", "language", "page_count",
            "filename", "source_url")
    return {"documents": [{k: d.get(k) for k in keys} for d in load_active_documents()], "index": index_stats()}


@app.post("/search", tags=["documents"])
def search(body: SearchIn, user: dict = Depends(rate_limited)):
    """Recherche documentaire hybride (sans LLM) : passages avec document et page exacte."""
    from src.retrieval import hybrid

    res = hybrid.search(body.query, user["role"], k=body.k)
    return {"query": body.query, "query_en": res.query_en, "documents": res.documents,
            "timings_ms": res.timings_ms, "sources": res.sources}


# ---------------------------------------------------------------------------
# Questions documentaires et photographies (workflow LangGraph)
# ---------------------------------------------------------------------------
def _workflow_out(r: dict) -> dict:
    return {k: r.get(k) for k in ("thread_id", "status", "intent", "equipment_id", "final", "answer", "history",
                                  "open_tickets", "draft", "interrupt", "review", "events")}


class ResumeIn(BaseModel):
    action: Literal["submit", "cancel", "keep"]


@app.post("/workflow/{thread_id}/resume", tags=["assistant"])
def resume_workflow(thread_id: str, body: ResumeIn, user: dict = Depends(current_user)):
    """Reprendre un workflow interrompu (interrupt LangGraph) avec la décision de l'utilisateur qui l'a lancé."""
    from src.agent import workflow

    try:
        return _workflow_out(workflow.resume(user, thread_id, body.action))
    except PermissionError as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from None


@app.post("/ask", tags=["assistant"])
def ask(body: AskIn, user: dict = Depends(rate_limited)):
    """Question documentaire (réponse sourcée). Peut aboutir à une demande d'approbation de ticket."""
    from src.agent import workflow

    return _workflow_out(workflow.start(user, body.question))


@app.post("/analyze", tags=["assistant"])
async def analyze(image: UploadFile = File(...), question: str = Form("", max_length=2000),
                  user: dict = Depends(rate_limited)):
    """Analyse d'une photographie d'équipement (PNG/JPEG/WebP, 8 Mo max)."""
    from PIL import Image

    data = await image.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "Image trop volumineuse (8 Mo max).")
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()
        fmt = (img.format or "").upper()
    except Exception:
        raise HTTPException(400, "Fichier image invalide.") from None
    if fmt not in ("PNG", "JPEG", "WEBP"):
        raise HTTPException(415, "Formats acceptés : PNG, JPEG, WebP.")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / f"{uuid.uuid4().hex}.{fmt.lower()}"      # nom serveur, jamais celui du client
    path.write_bytes(data)
    from starlette.concurrency import run_in_threadpool

    from src.agent import workflow

    r = await run_in_threadpool(workflow.start, user, question, str(path))
    return _workflow_out(r)


@app.post("/agent/ask", tags=["assistant"])
def agent_ask(body: AskIn, user: dict = Depends(rate_limited)):
    """Agent ReAct LangGraph (Qwen3 + outils PGVector/MCP) ; l'identité est fixée par le backend."""
    from src.agent.graph import ask_agent

    r = ask_agent(body.question, verbose=False, user=user)
    return {"answer": r["answer"], "tool_calls": [{"tool": s["tool"], "args": s["args"]} for s in r["tool_calls"]],
            "sources": r["sources"], "images": r["images"]}


# ---------------------------------------------------------------------------
# Maintenance : historique via MCP, tickets avec validation humaine
# ---------------------------------------------------------------------------
def _mcp_result(res: dict) -> dict:
    if res.get("status") == "error":
        code = {"forbidden": 403, "invalid_request": 400, "mcp_unavailable": 503}.get(res.get("code"), 502)
        raise HTTPException(code, res.get("message"))
    return res


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (AuthorizationError, TokenError) as exc:
        raise _forbidden(exc) from None
    except ValueError as exc:
        msg = str(exc)
        raise HTTPException(404 if "introuvable" in msg else 409 if "impossible" in msg or "non modifiable" in msg
                            else 400, msg) from None


@app.get("/equipment", tags=["maintenance"])
def equipment(user: dict = Depends(current_user)):
    return {"equipment": _call(tickets.list_equipment, user)}


@app.get("/history/{equipment_id}", tags=["maintenance"])
def history(equipment_id: str, user: dict = Depends(current_user)):
    """Historique d'un équipement, servi par le serveur MCP."""
    from src.mcp import client as mcp

    return _mcp_result(mcp.safe_call(mcp.get_equipment_history, user, equipment_id))


@app.get("/interventions/search", tags=["maintenance"])
def interventions_search(q: str = "", equipment_id: str = "", user: dict = Depends(current_user)):
    from src.mcp import client as mcp

    return _mcp_result(mcp.safe_call(mcp.search_interventions, user, q, equipment_id))


@app.post("/interventions", tags=["maintenance"], status_code=201)
def record_intervention(body: InterventionIn, user: dict = Depends(current_user)):
    """Enregistrer une intervention réalisée (via MCP, selon les permissions)."""
    from src.mcp import client as mcp

    return _mcp_result(mcp.safe_call(mcp.record_intervention, user, body.equipment_id.upper(), body.date,
                                     body.symptom, body.action, body.technician, body.status))


@app.get("/tickets", tags=["tickets"])
def list_tickets(status_filter: str = "", equipment_id: str = "", user: dict = Depends(current_user)):
    return {"tickets": _call(tickets.list_tickets, user, status_filter or None, equipment_id or None)}


@app.post("/tickets", tags=["tickets"], status_code=201)
def create_ticket(body: TicketIn, user: dict = Depends(current_user)):
    """Créer un ticket au statut BROUILLON."""
    return _call(tickets.create_ticket, user, body.equipment_id, title=body.title, description=body.description,
                 symptoms=body.symptoms, diagnosis=body.diagnosis, probable_cause=body.probable_cause,
                 recommended_action=body.recommended_action, sources=body.sources, priority=body.priority)


@app.get("/tickets/{ticket_id}", tags=["tickets"])
def get_ticket(ticket_id: int, user: dict = Depends(current_user)):
    return {**_call(tickets.get_ticket, user, ticket_id), "events": _call(tickets.ticket_events, user, ticket_id)}


@app.patch("/tickets/{ticket_id}", tags=["tickets"])
def update_ticket(ticket_id: int, body: TicketPatch, user: dict = Depends(current_user)):
    return _call(tickets.update_ticket, user, ticket_id, **body.model_dump(exclude_none=True))


@app.post("/tickets/{ticket_id}/submit", tags=["tickets"])
def submit_ticket(ticket_id: int, body: DecisionIn | None = None, user: dict = Depends(current_user)):
    """BROUILLON → EN ATTENTE DE VALIDATION."""
    return _call(tickets.submit_ticket, user, ticket_id, (body.comment if body else ""))


@app.post("/tickets/{ticket_id}/validate", tags=["tickets"])
def validate_ticket(ticket_id: int, body: DecisionIn, user: dict = Depends(current_user)):
    """EN ATTENTE → VALIDÉ (responsable humain, contenu affiché vérifié par empreinte).

    La validation émet un jeton d'approbation à usage unique, transmis par le
    backend à l'outil MCP ``create_ticket`` qui crée l'ordre de travail. Le jeton
    n'est jamais renvoyé au client.
    """
    from src.maintenance import approval

    return _call(approval.validate_and_transmit, {**user, "channel": "api"}, ticket_id, body.comment,
                 body.content_hash)


@app.post("/tickets/{ticket_id}/transmit", tags=["tickets"])
def transmit_ticket(ticket_id: int, user: dict = Depends(current_user)):
    """Retransmettre via MCP un ticket VALIDÉ non transmis (même responsable, nouveau jeton)."""
    from src.maintenance import approval

    return _call(approval.retransmit, {**user, "channel": "api"}, ticket_id)


@app.post("/tickets/{ticket_id}/cancel", tags=["tickets"])
def cancel_ticket(ticket_id: int, body: DecisionIn | None = None, user: dict = Depends(current_user)):
    """BROUILLON → ANNULÉ (abandon par l'auteur ou un responsable)."""
    return _call(tickets.cancel_ticket, user, ticket_id, (body.comment if body else ""))


@app.post("/tickets/{ticket_id}/refuse", tags=["tickets"])
def refuse_ticket(ticket_id: int, body: DecisionIn, user: dict = Depends(current_user)):
    """EN ATTENTE → REFUSÉ (responsable humain, motif obligatoire)."""
    return _call(tickets.refuse_ticket, user, ticket_id, body.comment, body.content_hash)


@app.post("/tickets/{ticket_id}/revise", tags=["tickets"])
def revise_ticket(ticket_id: int, user: dict = Depends(current_user)):
    """REFUSÉ → BROUILLON (reprise par l'auteur)."""
    return _call(tickets.revise_ticket, user, ticket_id)


# ---------------------------------------------------------------------------
# n8n : alertes entrantes signées -> BROUILLON uniquement
# ---------------------------------------------------------------------------
@app.post("/integrations/n8n/alerts", tags=["n8n"], status_code=201)
async def n8n_alert(request: Request, response: Response, x_maintidoc_timestamp: str | None = Header(None),
                    x_maintidoc_signature: str | None = Header(None),
                    x_maintidoc_event_id: str | None = Header(None)):
    """Créer un BROUILLON depuis une alerte n8n signée (HMAC-SHA256). Soumission et validation restent humaines."""
    body = await request.body()
    if len(body) > 16_384:
        raise HTTPException(413, "Alerte trop volumineuse (16 Ko maximum).")
    try:
        n8n.verify(body, x_maintidoc_timestamp, x_maintidoc_signature)
    except n8n.SignatureError as exc:
        log_access("n8n_alert", None, None, False, str(exc))
        raise HTTPException(401, str(exc)) from None
    rate_limited({"email": "service:n8n"})
    try:
        alert = AlertIn.model_validate_json(body)
    except ValidationError as exc:
        raise HTTPException(422, [{"champ": ".".join(map(str, e["loc"])), "erreur": e["msg"]}
                                  for e in exc.errors()]) from None
    result = await run_in_threadpool(_call, n8n.receive_alert, x_maintidoc_event_id or "", body, alert.model_dump())
    if result["duplicate"]:
        response.status_code = 200
    return result
