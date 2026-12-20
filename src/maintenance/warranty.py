"""
Outil LOCAL ``consulter_garantie`` (scénario SAV : catégorie « Garantie »).

Distinct des outils MCP distants (historique, tickets) et du RAG documentaire
multimodal (catégorie « Documentation et photo ») : il lit directement la table
``machines`` de la base locale et ne fait appel à aucun LLM.

Les dates de mise en service et durées de garantie des équipements de
démonstration sont des DONNÉES FICTIVES (aucun contrat réel) ; elles sont
ajoutées par migration additive uniquement quand elles sont absentes.
"""

from __future__ import annotations

import calendar
from datetime import date

from src.database.connection import get_connection
from src.security.permissions import AuthorizationError, check_machine_access, log_access

DEMO_WARRANTY = {   # code -> (mise en service, durée en mois, fournisseur)
    "PMP-101": ("2024-03-15", 36, "Grundfos (pompe CR)"),
    "PMP-102": ("2022-01-10", 24, "Grundfos (pompe CR)"),
    "PMP-103": ("2025-09-01", 24, "Grundfos (pompe CR)"),
    "PMP-104": ("2023-05-20", 36, "Grundfos (pompe CRN)"),
    "CMP-204": ("2023-11-02", 24, "Atlas Copco"),
    "CMP-205": ("2021-06-30", 24, "Atlas Copco"),
    "CMP-206": ("2025-02-14", 36, "Atlas Copco"),
    "CMP-207": ("2024-10-01", 24, "Atlas Copco"),
    "BRG-301": ("2025-04-01", 12, "SKF (roulements)"),
    "BRG-302": ("2023-08-15", 12, "SKF (roulements)"),
    "CNV-305": ("2022-03-01", 24, "Intégrateur convoyeur"),
}
EXCLUSIONS = ("usure normale des pièces d'usure (garnitures mécaniques, joints, roulements, filtres, courroies)",
              "utilisation hors des conditions du manuel constructeur",
              "intervention non conforme ou par une personne non habilitée")
ROLES = ("technicien", "responsable")
_ready = False


def init_schema() -> None:
    global _ready
    if _ready:
        return
    with get_connection() as conn:
        conn.autocommit = True
        for col, typ in (("mise_en_service", "TEXT"), ("garantie_mois", "INTEGER"), ("fournisseur", "TEXT")):
            conn.execute(f"ALTER TABLE machines ADD COLUMN IF NOT EXISTS {col} {typ}")
        for code, (start, months, supplier) in DEMO_WARRANTY.items():
            conn.execute("UPDATE machines SET mise_en_service=%s, garantie_mois=%s, fournisseur=%s "
                         "WHERE code=%s AND mise_en_service IS NULL", (start, months, supplier, code))
    _ready = True


def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    y, m = d.year + y, m + 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def consulter_garantie(actor: dict, equipment_id: str, today: date | None = None) -> dict:
    """État de garantie d'un équipement du périmètre de l'utilisateur (outil local, lecture seule)."""
    init_schema()
    code = (equipment_id or "").strip().upper()
    if actor.get("role") not in ROLES:
        log_access("consulter_garantie", actor.get("email"), actor.get("role"), False, "rôle non autorisé")
        raise AuthorizationError("Votre rôle ne permet pas de consulter les garanties.")
    check_machine_access(actor, code)
    with get_connection() as conn:
        row = conn.execute("SELECT code, nom, mise_en_service, garantie_mois, fournisseur FROM machines "
                           "WHERE code=%s", (code,)).fetchone()
    if not row:
        raise ValueError(f"Équipement inconnu : {code}")
    if not row[2] or not row[3]:
        return {"status": "inconnu", "equipment_id": code, "name": row[1],
                "message": "Aucune donnée de garantie enregistrée pour cet équipement."}
    today = today or date.today()
    start = date.fromisoformat(row[2])
    end = _add_months(start, int(row[3]))
    remaining = (end - today).days
    log_access("consulter_garantie", actor.get("email"), actor.get("role"), True, code)
    return {"status": "sous_garantie" if remaining >= 0 else "expiree", "equipment_id": code, "name": row[1],
            "supplier": row[4], "commissioning_date": start.isoformat(), "duration_months": int(row[3]),
            "end_date": end.isoformat(), "days_remaining": remaining, "exclusions": list(EXCLUSIONS),
            "data_origin": "données de démonstration (fictives)",
            "next_step": ("Contacter le SAV du fournisseur avec le numéro d'équipement et l'historique "
                          "d'intervention" if remaining >= 0 else
                          "Garantie expirée : intervention à la charge du site (ticket de maintenance interne)")}
