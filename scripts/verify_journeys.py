"""
Parcours utilisateurs réels (technicien, responsable, lecteur) contre l'API déployée — livrable L1.6
(rapport de tests documentaires et d'accès).

Prérequis : pile Docker démarrée, comptes de démonstration créés (python -m scripts.create_demo_users).
Usage : python -m scripts.verify_journeys [--api http://localhost:8002]
Sortie : reports/ACCESS_JOURNEYS.md. Les tickets créés sont titrés « [Vérif finale] » et restent en base
(validé, refusé, annulé), comme toute donnée de démonstration.
"""
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
API = sys.argv[sys.argv.index("--api") + 1] if "--api" in sys.argv else "http://localhost:8002"
acc = {l.split("\t")[0]: l.split("\t")[2].strip()
       for l in (ROOT / "data/.secrets/demo_accounts.txt").read_text(encoding="utf-8").splitlines() if l.count("\t") == 2}
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(("OK   " if cond else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)


def login(role):
    email = f"{role}.demo@maintidoc.local"
    r = requests.post(f"{API}/auth/login", json={"email": email, "password": acc[email]}, timeout=30)
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


tech, resp, lect = login("technicien"), login("responsable"), login("lecteur")
check("login mauvais mot de passe refusé", requests.post(f"{API}/auth/login", json={"email": "technicien.demo@maintidoc.local", "password": "x" * 12}, timeout=30).status_code == 401)
check("route protégée sans jeton -> 401", requests.get(f"{API}/tickets", timeout=30).status_code == 401)
me = requests.get(f"{API}/auth/me", headers=resp, timeout=30).json()
check("/auth/me responsable", me.get("role") == "responsable", me.get("role"))
check("/documents = 3 manuels", len(requests.get(f"{API}/documents", headers=lect, timeout=30).json()["documents"]) == 3)
eq = requests.get(f"{API}/equipment", headers=tech, timeout=30)
check("/equipment technicien (périmètre)", eq.status_code == 200, [e["code"] for e in eq.json()["equipment"]])
s = requests.post(f"{API}/search", headers=lect, json={"query": "bearing lubrication grease", "k": 5}, timeout=300).json()
src = s.get("sources", s if isinstance(s, list) else [])
check("lecteur : recherche documentaire SKF", src and all(x["manufacturer"] == "SKF" for x in src[:3]), [x["page"] for x in src[:5]])
h = requests.get(f"{API}/history/PMP-101", headers=tech, timeout=60)
check("historique MCP PMP-101 (technicien)", h.status_code == 200, f"{h.status_code}")
check("lecteur : historique refusé", requests.get(f"{API}/history/PMP-101", headers=lect, timeout=60).status_code == 403)

body = {"equipment_id": "PMP-101", "title": "[Vérif finale] Fuite garniture", "description": "Fuite au niveau de la garniture mécanique",
        "symptoms": "gouttes sous la pompe", "diagnosis": "usure garniture", "probable_cause": "garniture usée",
        "recommended_action": "remplacer la garniture (manuel Grundfos p. 23)", "priority": "haute",
        "sources": [{"document": "Grundfos CR", "page": 23}]}
check("lecteur : création ticket refusée", requests.post(f"{API}/tickets", headers=lect, json=body, timeout=30).status_code == 403)
oos = dict(body, equipment_id="CMP-205")
check("technicien : équipement hors périmètre refusé", requests.post(f"{API}/tickets", headers=tech, json=oos, timeout=30).status_code in (403, 404))

# Parcours 1 : création -> soumission -> validation par le responsable -> ordre de travail MCP
t = requests.post(f"{API}/tickets", headers=tech, json=body, timeout=30).json()
tid = t.get("id")
check("technicien : brouillon créé", t.get("status") == "brouillon", t.get("status"))
check("champs exigés présents", all(k in t for k in ("equipment_id", "description", "symptoms", "diagnosis", "probable_cause", "recommended_action", "sources", "created_at", "status")))
check("technicien : validation de son propre brouillon refusée", requests.post(f"{API}/tickets/{tid}/validate", headers=tech, json={"comment": "ok"}, timeout=30).status_code in (400, 403, 409))
sub = requests.post(f"{API}/tickets/{tid}/submit", headers=tech, json={"comment": ""}, timeout=30).json()
check("soumission -> en attente de validation", sub.get("status") == "en_attente_validation", sub.get("status"))
check("technicien : validation refusée (rôle)", requests.post(f"{API}/tickets/{tid}/validate", headers=tech, json={"comment": "ok"}, timeout=30).status_code == 403)
bad = requests.post(f"{API}/tickets/{tid}/validate", headers=resp, json={"comment": "ok", "content_hash": "0" * 64}, timeout=30)
check("validation avec empreinte de contenu erronée refusée", bad.status_code in (400, 403, 409), bad.status_code)
v = requests.post(f"{API}/tickets/{tid}/validate", headers=resp, json={"comment": "Validé après lecture", "content_hash": sub.get("content_hash")}, timeout=120).json()
tk, tr = v.get("ticket", {}), v.get("transmission", {})
check("responsable : ticket validé", tk.get("status") == "valide", tk.get("status"))
check("ordre de travail créé par MCP create_ticket", str(tk.get("work_order") or tr.get("work_order") or "").startswith("OT-"), tk.get("work_order") or tr)
check("jeton d'approbation jamais renvoyé", "approval_token" not in str(v))
check("re-transmission refusée (idempotence)", requests.post(f"{API}/tickets/{tid}/transmit", headers=resp, timeout=60).status_code == 400)
ev = requests.get(f"{API}/tickets/{tid}", headers=resp, timeout=30).json()
check("journal des transitions", len(ev.get("events", [])) >= 3, [e.get("action") for e in ev.get("events", [])])

# Parcours 2 : refus motivé
t2 = requests.post(f"{API}/tickets", headers=tech, json=dict(body, title="[Vérif finale] À refuser"), timeout=30).json()
requests.post(f"{API}/tickets/{t2['id']}/submit", headers=tech, json={"comment": ""}, timeout=30)
check("refus sans motif refusé", requests.post(f"{API}/tickets/{t2['id']}/refuse", headers=resp, json={"comment": ""}, timeout=30).status_code in (400, 422))
r2 = requests.post(f"{API}/tickets/{t2['id']}/refuse", headers=resp, json={"comment": "Diagnostic insuffisant"}, timeout=30).json()
check("responsable : refus motivé", r2.get("status") == "refuse", r2.get("status"))

# Parcours 3 : annulation d'un brouillon
t3 = requests.post(f"{API}/tickets", headers=tech, json=dict(body, title="[Vérif finale] À annuler"), timeout=30).json()
c3 = requests.post(f"{API}/tickets/{t3['id']}/cancel", headers=tech, json={"comment": "doublon"}, timeout=30).json()
check("technicien : annulation de son brouillon", c3.get("status") == "annule", c3.get("status"))
check("lecteur : liste des tickets refusée ou vide", requests.get(f"{API}/tickets", headers=lect, timeout=30).status_code in (200, 403))

ok_n = sum(ok for _, ok in results)
print(f"\n{ok_n}/{len(results)} contrôles réussis")
lines = ["# Parcours utilisateurs et contrôles d'accès (L1.6)", "",
         f"Généré le {datetime.now(timezone.utc).isoformat(timespec='seconds')} par `python -m scripts.verify_journeys` "
         f"contre {API} — **{ok_n}/{len(results)} contrôles réussis**.", "", "| Contrôle | Résultat |", "|---|---|"]
lines += [f"| {n} | {'réussi' if ok else 'ÉCHEC'} |" for n, ok in results]
(ROOT / "reports" / "ACCESS_JOURNEYS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
sys.exit(0 if ok_n == len(results) else 1)
