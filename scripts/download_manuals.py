"""
Télécharge les manuels du corpus actif depuis leurs URL officielles et vérifie leur empreinte SHA-256.

Les PDF constructeurs ne sont pas versionnés (droits d'auteur). Leur source, leur taille et leur
SHA-256 sont dans data/pdf/metadata/documents_manifest.json. Un fichier déjà présent et intègre
n'est pas retéléchargé ; un fichier dont l'empreinte diffère est refusé (rien n'est écrasé).

Usage :
    python -m scripts.download_manuals [--dest DOSSIER]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "pdf" / "metadata" / "documents_manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(doc: dict, base: Path) -> str:
    target = base / doc["path"]
    if target.is_file():
        return "présent" if sha256(target) == doc["sha256"] else "PRÉSENT MAIS EMPREINTE DIFFÉRENTE (non modifié)"
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(suffix=".pdf", dir=target.parent)
    os.close(fd)  # Windows : le fichier temporaire doit être fermé avant d'être réécrit ou supprimé
    tmp = Path(tmp_name)
    try:
        with requests.get(doc["download_url"], stream=True, timeout=60,
                          headers={"User-Agent": "MaintiDoc-corpus-downloader"}) as r, tmp.open("wb") as f:
            r.raise_for_status()
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)
        digest = sha256(tmp)
        if digest != doc["sha256"]:
            return f"ÉCHEC : empreinte {digest[:12]}… au lieu de {doc['sha256'][:12]}… (version modifiée en ligne ?)"
        tmp.replace(target)
        return "téléchargé et vérifié"
    finally:
        tmp.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--dest", type=Path, default=ROOT, help="Racine de destination (défaut : le projet)")
    args = parser.parse_args()
    docs = json.loads(MANIFEST.read_text(encoding="utf-8"))["documents"]
    failures = 0
    for doc in docs:
        try:
            status = download(doc, args.dest)
        except requests.RequestException as exc:
            status = f"ÉCHEC réseau : {exc.__class__.__name__}"
        failures += status.startswith(("ÉCHEC", "PRÉSENT MAIS"))
        print(f"{doc['manufacturer']:<12} {doc['filename']} : {status}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
