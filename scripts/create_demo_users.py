"""
Comptes de démonstration MaintiDoc (idempotent, n'écrase aucun compte existant).

    technicien.demo@maintidoc.local   technicien  périmètre PMP-101, CMP-204, BRG-301
    responsable.demo@maintidoc.local  responsable valide/refuse les tickets
    lecteur.demo@maintidoc.local      lecteur     documentation seule

Les mots de passe sont générés aléatoirement (ou lus dans DEMO_PASSWORD) et
écrits dans data/.secrets/demo_accounts.txt (dossier ignoré par Git).

Usage : python -m scripts.create_demo_users
Docker : docker exec maintidoc-api python -m scripts.create_demo_users
"""

from __future__ import annotations

import os
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.database.models import create_user, get_user_by_email  # noqa: E402
from src.maintenance import service, tickets  # noqa: E402

ACCOUNTS = [
    ("technicien.demo@maintidoc.local", "technicien", ["PMP-101", "CMP-204", "BRG-301"]),
    ("responsable.demo@maintidoc.local", "responsable", []),
    ("lecteur.demo@maintidoc.local", "lecteur", []),
]


def main() -> None:
    tickets.init_schema()
    out = ROOT / "data" / ".secrets" / "demo_accounts.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for email, role, machines in ACCOUNTS:
        if get_user_by_email(email):
            print(f"existe déjà : {email} ({role})")
        else:
            password = os.getenv("DEMO_PASSWORD") or secrets.token_urlsafe(12)
            create_user(email, password, role)
            lines.append(f"{email}\t{role}\t{password}")
            print(f"créé : {email} ({role})")
        if machines:
            service.assign_machines(email, machines)
    if lines:
        with out.open("a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Mots de passe enregistrés dans {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
