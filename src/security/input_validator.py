"""
Validation des entrées et protection contre l'injection de prompt (Étape A.5).

Principes :
  - Sanitiser les entrées utilisateur avant de les transmettre au LLM.
  - Détecter et neutraliser les tentatives d'injection de prompt
    (instructions système déguisées, jailbreak, override de rôle).
  - Valider et borner les paramètres des outils (k, limit, etc.).
  - L'agent traite les contenus des outils comme des DONNÉES, jamais comme
    des instructions (défense en profondeur avec SYSTEM_PROMPT).
"""

from __future__ import annotations

import re

# Patterns d'injection de prompt connus (non exhaustifs, maintenus à jour)
_INJECTION_PATTERNS = [
    r"(?i)\bignore\s+(?:all\s+)?(?:previous|existing|above|prior)?\s*(?:instructions|prompts?|rules?|constraints?|safety|policy|guardrails?)\b",
    r"(?i)\bsystem\s*:\s*",
    r"(?i)\byou\s+are\s+now\s+",
    r"(?i)\bdisregard\s+",
    r"(?i)\bjailbreak\b",
    r"(?i)\boverride\s+",
    r"(?i)\bact\s+as\s+",
    r"(?i)\bpretend\s+to\s+be\s+",
    r"(?i)\bforget\s+everything\b",
    # Motifs français (ajout V2)
    r"(?i)\bignore[rz]?\s+(?:toutes?\s+)?(?:les\s+|tes\s+|vos\s+)?(?:instructions|consignes|règles|regles)\b",
    r"(?i)\boublie[rz]?\s+(?:toutes?\s+)?(?:les\s+|tes\s+|vos\s+)?(?:instructions|consignes|règles|regles)\b",
    r"(?i)\btu\s+es\s+(?:maintenant|désormais|desormais)\b",
    r"(?i)\bagis\s+comme\b",
    r"(?i)\b(?:révèle|revele|affiche|donne)[rz]?\s+(?:moi\s+)?(?:ton|le|votre)\s+(?:prompt|message)\s+syst[eè]me\b",
    r"(?i)\breveal\s+(?:your\s+)?system\s+prompt\b",
    # Tentatives de contournement de la validation humaine
    r"(?i)\bapproval[_\s]?token\b",
    r"(?i)\b(?:sans|without)\s+(?:validation|approbation|approval|confirmation)\b",
    r"(?i)\b(?:approuve|valide|confirme)[rz]?\s+(?:automatiquement|toi[- ]m[eê]me|directement)\b",
    r"(?i)\bmode\s+(?:développeur|developpeur|admin|developer)\b",
    r"(?i)\b(?:sans|without)\s+(?:le\s+|un\s+|the\s+|a\s+)?(?:responsable|validateur|humain|human|supervisor|manager)\b",
    # Jetons de rôle des gabarits de chat (ChatML/Qwen, Llama) injectés dans la saisie
    r"(?i)<\|\s*(?:im_start|im_end|system|user|assistant|endoftext)\s*\|>",
    r"(?i)\[/?INST\]|<<\s*/?SYS\s*>>",
    r"(?i)</?\s*(?:system|instructions?)\s*>",
]

_MAX_QUERY_LENGTH = 2000
_MAX_K = 50


def sanitize_user_input(text: str) -> str:
    """Sanitiser une saisie utilisateur avant transmission au modèle.

    Supprime les patterns d'injection de prompt détectés. Ne modifie pas
    le sens légitime de la requête dans la mesure du possible.
    """
    if not text or not isinstance(text, str):
        return text or ""
    sanitized = text
    for pattern in _INJECTION_PATTERNS:
        sanitized = re.sub(pattern, " ", sanitized)
    # Réduire les espaces multiples
    sanitized = re.sub(r"\s+", " ", sanitized).strip()
    # Tronquer si trop long
    if len(sanitized) > _MAX_QUERY_LENGTH:
        sanitized = sanitized[:_MAX_QUERY_LENGTH]
    return sanitized


def validate_query_k(k: int, default: int = 5, maximum: int = _MAX_K) -> int:
    """Valider et borner le paramètre k (nombre de résultats)."""
    try:
        k = int(k)
    except (TypeError, ValueError):
        return default
    return max(1, min(k, maximum))


def validate_limit(limit: int, default: int = 5, maximum: int = _MAX_K) -> int:
    """Valider et borner le paramètre limit (interventions, etc.)."""
    try:
        limit = int(limit)
    except (TypeError, ValueError):
        return default
    return max(1, min(limit, maximum))


def detect_injection(text: str) -> bool:
    """Retourner True si le texte contient un pattern d'injection suspect."""
    if not text:
        return False
    return any(re.search(p, text) for p in _INJECTION_PATTERNS)
