"""
Backend FastAPI MaintiDoc (Étape 4 — Client Web, sécurité et déploiement).

Fournit une API structurée (OpenAPI) réutilisant les mêmes services
sécurisés que l'interface Streamlit :
- authentification JWT (mot de passe Argon2id, modèle `users` A.1),
- recherche documentaire / agent LangGraph,
- consultation de l'historique et des tickets via le serveur MCP (B.1),
- préparation et validation humaine des tickets.

L'identité de l'utilisateur provient exclusivement du jeton JWT
(``Authorization: Bearer <token>``). L'e-mail est injecté dans les appels
MCP côté serveur : le serveur MCP le vérifie en base, jamais une identité
libre transmise par le modèle.
"""

from __future__ import annotations

import json
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Path, Query, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.api.auth import authenticate_user, create_access_token, user_from_token
from src.agent.graph import ask_agent, stream_agent
from src.mcp import server as mcp_server
from src.mcp.client import (
    compute_approval_token,
    confirm_ticket as mcp_confirm_ticket,
    create_ticket as mcp_create_ticket,
    get_equipment_history as mcp_get_equipment_history,
    get_open_tickets as mcp_get_open_tickets,
    is_mcp_available,
)

app = FastAPI(
    title="MaintiDoc API",
    description="Assistant documentaire de maintenance industrielle — API sécurisée",
    version="0.1.0",
)

security = HTTPBearer(auto_error=False)


# ---------------------------------------------------------------------------
# Modèles de requête/réponse
# ---------------------------------------------------------------------------

class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class LoginRequest(BaseModel):
    email: str = Field(..., description="Adresse e-mail de l'utilisateur")
    password: str = Field(..., description="Mot de passe")


class UserOut(BaseModel):
    id: int
    email: str
    role: str
    is_active: bool


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question de l'utilisateur")
    image_path: Optional[str] = Field(
        None, description="Chemin d'une image jointe (dans data/)"
    )
    thread_id: Optional[str] = Field(None, description="Identifiant de conversation")
    resume: Optional[dict] = Field(
        None, description="Reprise après interruption (approbation humaine)"
    )
    reasoning: bool = Field(False, description="Afficher le raisonnement du LLM")


class TicketCreateRequest(BaseModel):
    equipment_id: str = Field(..., description="Code machine (ex. PMP-101)")
    title: str = Field(..., min_length=1, description="Titre de l'anomalie")
    description: str = Field(..., min_length=1, description="Description technique")
    approval_token: Optional[str] = Field(
        None, description="Jeton d'approbation (calculé si omis)"
    )


class TicketApproveRequest(BaseModel):
    approve: bool = Field(..., description="Approuver ou rejeter le brouillon")


# ---------------------------------------------------------------------------
# Dépendance d'authentification
# ---------------------------------------------------------------------------

async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
) -> dict:
    """Résoudre l'utilisateur courant depuis le jeton JWT.

    Lève HTTP 401 si aucun token, token invalide/expiré, ou compte
    inconnu/désactivé.
    """
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Non authentifié : jeton JWT requis.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user = user_from_token(credentials.credentials)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Jeton invalide, expiré ou compte désactivé.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


# ---------------------------------------------------------------------------
# Authentification
# ---------------------------------------------------------------------------

@app.post("/auth/login", response_model=Token, tags=["auth"])
def login(request: LoginRequest):
    """Authentifier un utilisateur et retourner un jeton JWT."""
    user = authenticate_user(request.email, request.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Identifiants invalides ou compte désactivé.",
        )
    token = create_access_token(
        {"sub": user["email"], "email": user["email"], "role": user["role"]}
    )
    return {"access_token": token, "token_type": "bearer"}


@app.get("/auth/me", response_model=UserOut, tags=["auth"])
def me(current_user: dict = Depends(get_current_user)):
    """Retourner l'utilisateur courant (depuis le jeton JWT)."""
    return current_user


@app.post("/auth/logout", tags=["auth"])
def logout():
    """Déconnexion (côté client : supprimer le jeton)."""
    return {"ok": True, "message": "Déconnecté."}


# ---------------------------------------------------------------------------
# Santé du service
# ---------------------------------------------------------------------------

@app.get("/health", tags=["système"])
def health():
    """Point de contrôle de santé du service."""
    return {
        "status": "ok",
        "mcp_available": is_mcp_available(),
    }


# ---------------------------------------------------------------------------
# Agent / recherche documentaire
# ---------------------------------------------------------------------------

@app.post("/ask", tags=["agent"])
def ask(request: AskRequest, current_user: dict = Depends(get_current_user)):
    """Interroger l'agent LangGraph (recherche documentaire et outils).

    L'identité de l'utilisateur provient du jeton JWT. Les outils MCP
    appelés par l'agent héritent de ce contexte (session Streamlit
    absente en dehors de l'interface web : les outils MCP retournent alors
    une erreur d'authentification proprement gérée ; utiliser les endpoints
    dédiés /history, /tickets, /create_ticket pour le MCP).
    """
    try:
        result = ask_agent(
            question=request.question,
            image_path=request.image_path,
            thread_id=request.thread_id,
            model=None,
            reasoning=request.reasoning,
            resume=request.resume,
        )
    except Exception as exc:  # ne pas exposer de trace interne
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Erreur lors de l'exécution de l'agent : {exc}",
        )
    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "images": result.get("images", []),
        "tables": result.get("tables", []),
        "pending_approvals": result.get("pending_approvals", []),
        "interruptions": result.get("interruptions", []),
        "tool_calls": result.get("tool_calls", []),
    }


# ---------------------------------------------------------------------------
# MCP — historique et tickets (identité depuis le JWT, vérifiée par le serveur)
# ---------------------------------------------------------------------------

@app.get("/history/{equipment_id}", tags=["mcp"])
def history(
    equipment_id: str = Path(..., description="Code machine (ex. PMP-101)"),
    current_user: dict = Depends(get_current_user),
):
    """Consulter l'historique des interventions d'un équipement via MCP."""
    try:
        return mcp_get_equipment_history(equipment_id, current_user["email"])
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )


@app.get("/tickets", tags=["mcp"])
def open_tickets(
    equipment_id: Optional[str] = Query(
        None, description="Filtrer par code machine (optionnel)"
    ),
    current_user: dict = Depends(get_current_user),
):
    """Consulter les tickets ouverts (non confirmés) du périmètre de l'utilisateur."""
    try:
        return mcp_get_open_tickets(equipment_id, current_user["email"])
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )


@app.post("/tickets", tags=["mcp"])
def create_ticket(
    request: TicketCreateRequest,
    current_user: dict = Depends(get_current_user),
):
    """Préparer un brouillon de ticket via MCP (statut pending_approval).

    L'approbation humaine explicite d'un responsable est requise avant
    toute confirmation (endpoint /tickets/{id}/approve).
    """
    try:
        result = mcp_create_ticket(
            request.equipment_id,
            request.title,
            request.description,
            request.approval_token,
            current_user["email"],
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    if result.get("status") == "rejected":
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content=result)
    return result


@app.post("/tickets/{ticket_id}/approve", tags=["mcp"])
def approve_ticket(
    ticket_id: int = Path(..., ge=1, description="Identifiant du brouillon"),
    request: TicketApproveRequest = ...,
    current_user: dict = Depends(get_current_user),
):
    """Confirmer un brouillon de ticket (réservé au rôle responsable).

    Vérifie que le contenu approuvé correspond au brouillon existant via
    le jeton d'approbation côté serveur MCP.
    """
    if not request.approve:
        return {
            "status": "rejected",
            "message": f"Ticket #{ticket_id} rejeté par {current_user['email']}.",
        }
    try:
        return mcp_confirm_ticket(ticket_id, current_user["email"])
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )


@app.get("/mcp/token", tags=["mcp"])
def mcp_token(
    equipment_id: str = Query(..., description="Code machine"),
    title: str = Query(..., description="Titre du ticket"),
    description: str = Query(..., description="Description du ticket"),
    current_user: dict = Depends(get_current_user),
):
    """Calculer le jeton d'approbation lié au contenu exact d'un ticket.

    À appeler avant /tickets pour obtenir le `approval_token` à transmettre.
    """
    return {
        "approval_token": compute_approval_token(
            equipment_id, title, description
        )
    }
