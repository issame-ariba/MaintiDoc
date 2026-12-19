"""
Génération du corpus de DÉMONSTRATION MaintiDoc (Étape 1).

La feuille de route demande 30 à 50 documents autorisés couvrant deux familles
d'équipements. Aucun manuel constructeur réel n'étant fourni avec le projet,
ce script produit un corpus FICTIF, explicitement marqué comme tel sur chaque
page (« Document de démonstration fictif — MaintiDoc »), pour deux familles :

    - pompes centrifuges   (PMP-101 … PMP-104)
    - compresseurs d'air   (CMP-204 … CMP-207)

Pour chaque équipement, 4 documents :
    manuel technique (public, avec schéma du panneau de commande),
    procédure de maintenance préventive (technicien),
    guide de dépannage / codes d'alarme (technicien),
    rapport de fiabilité (responsable uniquement : contrôle d'accès).

Un document est produit en version « scannée » (pages image uniquement) pour
exercer l'OCR local. Le script écrit aussi :
    data/corpus/catalog.json        métadonnées (famille, version, droits)
    data/eval/qrels.json            questions + documents/pages attendus
                                    (vérité terrain construite à la génération)
    data/eval/photos/*.png          « photos » synthétiques de panneaux

Les valeurs numériques sont inventées et cohérentes entre elles ; elles ne
doivent jamais être utilisées sur un équipement réel.

Usage : python -m scripts.build_demo_corpus
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "corpus"
EVAL_DIR = ROOT / "data" / "eval"
PHOTOS_DIR = EVAL_DIR / "photos"
BANNER = "Document de démonstration fictif — MaintiDoc (ne pas utiliser sur un équipement réel)"

W, H = 595, 842          # A4 en points
MARGIN = 50

# ---------------------------------------------------------------------------
# Paramètres des équipements (valeurs fictives, distinctes par modèle)
# ---------------------------------------------------------------------------
PUMPS = [
    dict(code="PMP-101", nom="Pompe hydraulique principale", modele="HydroCent HC-80",
         debit=80, hmt=45, puissance=18.5, vitesse=2900, p_huile=2.2, t_palier=75,
         joint="garniture mécanique simple GM-35", couple=42, vidange=2000, vib=4.5,
         orange="pression d'huile basse", code_orange="A12", mtbf=6100),
    dict(code="PMP-102", nom="Pompe de circulation eau glacée", modele="HydroCent HC-50",
         debit=50, hmt=32, puissance=7.5, vitesse=1450, p_huile=1.8, t_palier=70,
         joint="garniture mécanique double GM-28D", couple=35, vidange=3000, vib=3.5,
         orange="température palier élevée", code_orange="A21", mtbf=8400),
    dict(code="PMP-103", nom="Pompe de relevage des effluents", modele="HydroCent HC-120S",
         debit=120, hmt=18, puissance=11.0, vitesse=1450, p_huile=2.0, t_palier=80,
         joint="tresse d'étanchéité TR-12", couple=28, vidange=1500, vib=5.0,
         orange="niveau bas de la bâche", code_orange="A07", mtbf=4300),
    dict(code="PMP-104", nom="Pompe doseuse de process", modele="HydroCent HC-15D",
         debit=15, hmt=60, puissance=4.0, vitesse=2900, p_huile=2.5, t_palier=72,
         joint="garniture cartouche GC-22", couple=24, vidange=2500, vib=3.0,
         orange="colmatage du filtre d'aspiration", code_orange="A33", mtbf=7200),
]
COMPRESSORS = [
    dict(code="CMP-204", nom="Compresseur d'air industriel", modele="AeroVis AV-37",
         debit=6.1, pression=8.0, puissance=37, t_max=95, huile=18, filtre_air=2000,
         separateur=4000, courroie=55, orange="surchauffe étage 2", code_orange="E22",
         t_alarme=95, mtbf=5200),
    dict(code="CMP-205", nom="Compresseur d'air de secours", modele="AeroVis AV-22",
         debit=3.6, pression=7.5, puissance=22, t_max=100, huile=12, filtre_air=2500,
         separateur=4000, courroie=48, orange="filtre à air colmaté", code_orange="E14",
         t_alarme=100, mtbf=6900),
    dict(code="CMP-206", nom="Compresseur haute pression", modele="AeroVis AV-55HP",
         debit=8.2, pression=13.0, puissance=55, t_max=98, huile=25, filtre_air=1500,
         separateur=3000, courroie=62, orange="pression de refoulement excessive",
         code_orange="E31", t_alarme=98, mtbf=4100),
    dict(code="CMP-207", nom="Compresseur à vitesse variable", modele="AeroVis AV-45VSD",
         debit=7.4, pression=10.0, puissance=45, t_max=96, huile=20, filtre_air=2000,
         separateur=4000, courroie=0, orange="défaut ventilateur variateur",
         code_orange="E45", t_alarme=96, mtbf=7600),
]

SCANNED_DOC = "PMP-104_manuel_technique"     # exerce l'OCR local


# ---------------------------------------------------------------------------
# Mise en page minimale avec PyMuPDF
# ---------------------------------------------------------------------------
class Writer:
    def __init__(self, title: str, doc_id: str, version: str, access: str):
        self.doc = fitz.open()
        self.title, self.doc_id, self.version, self.access = title, doc_id, version, access
        self.page = None
        self.y = 0
        self.new_page()

    @property
    def page_no(self) -> int:
        return self.doc.page_count

    def new_page(self):
        self.page = self.doc.new_page(width=W, height=H)
        self.page.insert_text((MARGIN, 30), BANNER, fontsize=7, color=(0.6, 0, 0))
        self.page.insert_text(
            (MARGIN, H - 25),
            f"{self.doc_id} — version {self.version} — accès : {self.access} — page {self.doc.page_count}",
            fontsize=7, color=(0.4, 0.4, 0.4))
        self.y = 55

    def ensure(self, height: float):
        if self.y + height > H - 50:
            self.new_page()

    def html(self, html: str, est: float = 40):
        self.ensure(est)
        rect = fitz.Rect(MARGIN, self.y, W - MARGIN, H - 50)
        spare, _ = self.page.insert_htmlbox(rect, html, css="* {font-family: sans-serif; font-size: 10px;}")
        if spare < 0:                       # ne tient pas : nouvelle page
            self.new_page()
            rect = fitz.Rect(MARGIN, self.y, W - MARGIN, H - 50)
            spare, _ = self.page.insert_htmlbox(rect, html, css="* {font-family: sans-serif; font-size: 10px;}")
        self.y = (H - 50) - spare + 6

    def h1(self, text):
        self.html(f"<h1 style='font-size:16px'>{text}</h1>", 30)

    def h2(self, text):
        self.html(f"<h2 style='font-size:12px'>{text}</h2>", 60)

    def p(self, text):
        self.html(f"<p>{text}</p>", 40)

    def table(self, header: list[str], rows: list[list[str]], widths: list[float]):
        row_h = 16
        self.ensure(row_h * (len(rows) + 1) + 10)
        x0 = MARGIN
        y = self.y
        for r_i, row in enumerate([header] + rows):
            x = x0
            for c_i, cell in enumerate(row):
                rect = fitz.Rect(x, y, x + widths[c_i], y + row_h)
                self.page.draw_rect(rect, color=(0, 0, 0), width=0.6,
                                    fill=(0.9, 0.9, 0.9) if r_i == 0 else None)
                self.page.insert_textbox(rect + (3, 3, -2, 0), str(cell), fontsize=7.5,
                                         fontname="hebo" if r_i == 0 else "helv")
                x += widths[c_i]
            y += row_h
        self.y = y + 10

    def save(self, path: Path):
        self.doc.set_metadata({"title": self.title, "subject": BANNER,
                               "keywords": f"{self.doc_id};v{self.version};{self.access}"})
        self.doc.save(path)
        self.doc.close()


def draw_panel(page, rect: fitz.Rect, eq: dict, family: str, lit: str | None = None):
    """Schéma vectoriel du panneau de commande (voyants vert/orange/rouge)."""
    page.draw_rect(rect, color=(0.2, 0.2, 0.2), fill=(0.85, 0.87, 0.9), width=1.5)
    page.insert_text((rect.x0 + 10, rect.y0 + 18), f"Panneau {eq['modele']} — {eq['code']}",
                     fontsize=9, fontname="hebo")
    leds = [("RUN", (0.1, 0.7, 0.2), "marche normale"),
            ("ALARME", (1.0, 0.55, 0.0), eq["orange"]),
            ("DÉFAUT", (0.85, 0.1, 0.1), "arrêt sur défaut")]
    if family == "compresseur":
        leds.append(("CHARGE", (0.1, 0.4, 0.9), "compresseur en charge"))
    for i, (label, color, _) in enumerate(leds):
        cx = rect.x0 + 40 + i * 70
        cy = rect.y0 + 55
        on = lit is None or lit == label
        fill = color if on else tuple(0.55 + 0.3 * c for c in color)
        page.draw_circle((cx, cy), 13, color=(0, 0, 0), fill=fill, width=1)
        page.insert_text((cx - 18, cy + 28), label, fontsize=7)
    disp = fitz.Rect(rect.x1 - 120, rect.y0 + 35, rect.x1 - 15, rect.y0 + 70)
    page.draw_rect(disp, color=(0, 0, 0), fill=(0.05, 0.15, 0.05))
    page.insert_text((disp.x0 + 10, disp.y0 + 23),
                     eq["code_orange"] if lit == "ALARME" else "OK", fontsize=14, color=(0.3, 1, 0.3))
    if family == "compresseur":
        page.draw_circle((rect.x1 - 65, rect.y0 + 110), 22, color=(0, 0, 0), fill=(1, 1, 1))
        page.draw_line((rect.x1 - 65, rect.y0 + 110), (rect.x1 - 50, rect.y0 + 96), width=2)
        page.insert_text((rect.x1 - 82, rect.y0 + 145), "bar", fontsize=7)
    else:
        page.draw_rect(fitz.Rect(rect.x1 - 100, rect.y0 + 90, rect.x1 - 30, rect.y0 + 130),
                       color=(0, 0, 0), fill=(0.6, 0.6, 0.65))
        page.insert_text((rect.x1 - 95, rect.y0 + 145), "ARRÊT D'URGENCE", fontsize=6)


# ---------------------------------------------------------------------------
# Contenu des documents
# ---------------------------------------------------------------------------
def pump_docs(eq: dict) -> list[dict]:
    c = eq["code"]
    docs = []

    # 1. Manuel technique (public, schéma du panneau)
    w = Writer(f"Manuel technique {eq['modele']} ({c})", f"{c}_manuel_technique", "2.1", "public")
    w.h1(f"Manuel technique — {eq['nom']} {eq['modele']}")
    w.p(f"Ce manuel décrit la {eq['nom'].lower()} repérée {c}, de type pompe centrifuge "
        f"monocellulaire {eq['modele']}. Il s'adresse aux techniciens de maintenance habilités.")
    w.h2("1. Caractéristiques nominales")
    w.table(["Grandeur", "Valeur", "Unité"], [
        ["Débit nominal", str(eq["debit"]), "m3/h"],
        ["Hauteur manométrique totale", str(eq["hmt"]), "m"],
        ["Puissance moteur", str(eq["puissance"]), "kW"],
        ["Vitesse de rotation", str(eq["vitesse"]), "tr/min"],
        ["Pression d'huile minimale", str(eq["p_huile"]), "bar"],
        ["Température maximale palier", str(eq["t_palier"]), "°C"],
        ["Étanchéité d'arbre", eq["joint"], "-"],
    ], [220, 170, 100])
    p_carac = w.page_no
    w.h2("2. Panneau de commande et signification des voyants")
    w.ensure(170)
    draw_panel(w.page, fitz.Rect(MARGIN, w.y, MARGIN + 330, w.y + 155), eq, "pompe")
    w.y += 162
    w.p(f"Figure 1 : panneau de commande de la pompe {c}. Le voyant vert RUN indique la marche "
        f"normale. Le voyant orange ALARME s'allume en cas de {eq['orange']} et l'afficheur indique "
        f"le code {eq['code_orange']} ; la pompe continue de fonctionner mais une intervention doit "
        f"être planifiée sous 24 heures. Le voyant rouge DÉFAUT signale un arrêt automatique.")
    p_panel = w.page_no
    w.h2("3. Limites d'utilisation")
    w.p(f"Ne jamais faire fonctionner la pompe {c} à vanne de refoulement fermée plus de 30 secondes. "
        f"Le niveau vibratoire admissible est de {eq['vib']} mm/s RMS mesuré sur palier.")
    p_limits = w.page_no
    docs.append(dict(writer=w, family="pompe", type="manuel_technique", access="public",
                     qa=[
                         (f"Quel est le débit nominal de la pompe {c} ?", p_carac, f"{eq['debit']} m3/h"),
                         (f"Que signifie le voyant orange sur le panneau de la pompe {c} ?", p_panel, eq["orange"]),
                         (f"Quel niveau de vibration est admissible pour la {c} ?", p_limits, f"{eq['vib']} mm/s"),
                         (f"What is the rated motor power of pump {c}?", p_carac, f"{eq['puissance']} kW"),
                     ], figure=dict(page=p_panel, label="panneau de commande", lit=None)))

    # 2. Procédure de maintenance préventive (technicien)
    w = Writer(f"Maintenance préventive {c}", f"{c}_maintenance_preventive", "1.4", "technicien")
    w.h1(f"Procédure de maintenance préventive — pompe {c}")
    w.p("Avant toute intervention : consignation électrique et mécanique, vidange du corps de pompe, "
        "port des EPI (gants, lunettes). Cette procédure ne remplace pas l'habilitation du technicien.")
    w.h2("1. Périodicités")
    w.table(["Opération", "Périodicité", "Remarque"], [
        ["Contrôle visuel des fuites", "hebdomadaire", "garniture et brides"],
        ["Mesure vibratoire paliers", "mensuelle", f"seuil {eq['vib']} mm/s"],
        ["Vidange huile des paliers", f"{eq['vidange']} h", "huile ISO VG 68"],
        ["Contrôle alignement accouplement", "semestrielle", "tolérance 0,05 mm"],
    ], [200, 120, 170])
    p_per = w.page_no
    w.h2("2. Remplacement de l'étanchéité d'arbre")
    w.p(f"Étanchéité montée : {eq['joint']}. Déposer le moteur, extraire l'accouplement, déposer le "
        f"fouloir puis l'ensemble tournant. Remonter avec un joint neuf et serrer les vis du fouloir "
        f"au couple de {eq['couple']} N.m en croix. Purger le circuit avant redémarrage.")
    p_joint = w.page_no
    docs.append(dict(writer=w, family="pompe", type="maintenance_preventive", access="technicien", qa=[
        (f"Tous les combien faut-il vidanger l'huile des paliers de la pompe {c} ?", p_per, f"{eq['vidange']} h"),
        (f"Quel couple de serrage pour le fouloir lors du remplacement du joint de la {c} ?", p_joint, f"{eq['couple']} N.m"),
        (f"Quelle tolérance d'alignement de l'accouplement pour la pompe {c} ?", p_per, "0,05 mm"),
    ]))

    # 3. Guide de dépannage (technicien)
    w = Writer(f"Dépannage {c}", f"{c}_guide_depannage", "3.0", "technicien")
    w.h1(f"Guide de dépannage et codes d'alarme — pompe {c}")
    w.p("Ce guide liste les codes affichés sur le panneau de commande, leurs causes probables et "
        "les actions recommandées. Il ne constitue pas un diagnostic garanti.")
    w.table(["Code", "Voyant", "Cause probable", "Action recommandée"], [
        [eq["code_orange"], "orange", eq["orange"], "contrôler et planifier sous 24 h"],
        ["F01", "rouge", "surintensité moteur", "consigner, contrôler le moteur"],
        ["F05", "rouge", "cavitation détectée", "vérifier NPSH et vanne aspiration"],
        ["A40", "orange", "dérive capteur pression", "recalibrer le transmetteur"],
    ], [50, 50, 170, 220])
    p_codes = w.page_no
    w.h2("Fuite au niveau de l'étanchéité")
    w.p(f"Une fuite goutte à goutte supérieure à 10 gouttes par minute sur la {eq['joint']} impose son "
        f"remplacement (voir procédure de maintenance préventive {c}).")
    p_fuite = w.page_no
    docs.append(dict(writer=w, family="pompe", type="guide_depannage", access="technicien", qa=[
        (f"Que signifie le code {eq['code_orange']} sur la pompe {c} ?", p_codes, eq["orange"]),
        (f"Que faire en cas de code F05 sur la {c} ?", p_codes, "NPSH"),
        (f"À partir de combien de gouttes par minute faut-il remplacer l'étanchéité de la {c} ?", p_fuite, "10 gouttes"),
    ]))

    # 4. Rapport de fiabilité (responsable)
    w = Writer(f"Fiabilité {c}", f"{c}_rapport_fiabilite", "1.0", "responsable")
    w.h1(f"Rapport de fiabilité — pompe {c} (diffusion restreinte)")
    w.p(f"Le MTBF observé de la pompe {c} sur les 24 derniers mois est de {eq['mtbf']} heures. "
        f"Le coût moyen d'une intervention corrective est estimé à {eq['mtbf'] // 4} unités monétaires.")
    p_rel = w.page_no
    docs.append(dict(writer=w, family="pompe", type="rapport_fiabilite", access="responsable", qa=[
        (f"Quel est le MTBF observé de la pompe {c} ?", p_rel, f"{eq['mtbf']} heures"),
    ]))
    return docs


def compressor_docs(eq: dict) -> list[dict]:
    c = eq["code"]
    docs = []
    w = Writer(f"Manuel technique {eq['modele']} ({c})", f"{c}_manuel_technique", "4.2", "public")
    w.h1(f"Manuel technique — {eq['nom']} {eq['modele']}")
    w.p(f"Le compresseur {c} est un compresseur à vis lubrifié {eq['modele']}. Ce manuel présente "
        f"ses caractéristiques et son panneau de commande.")
    w.h2("1. Caractéristiques")
    w.table(["Grandeur", "Valeur", "Unité"], [
        ["Débit d'air libre", str(eq["debit"]), "m3/min"],
        ["Pression de service maximale", str(eq["pression"]), "bar"],
        ["Puissance moteur", str(eq["puissance"]), "kW"],
        ["Température de refoulement maximale", str(eq["t_max"]), "°C"],
        ["Volume d'huile", str(eq["huile"]), "L"],
    ], [220, 170, 100])
    p_carac = w.page_no
    w.h2("2. Panneau de commande")
    w.ensure(170)
    draw_panel(w.page, fitz.Rect(MARGIN, w.y, MARGIN + 360, w.y + 155), eq, "compresseur")
    w.y += 162
    w.p(f"Figure 1 : panneau du compresseur {c} avec manomètre. Voyant vert RUN : marche ; voyant bleu "
        f"CHARGE : compresseur en charge ; voyant orange ALARME : {eq['orange']} (code {eq['code_orange']}) ; "
        f"voyant rouge DÉFAUT : arrêt automatique. L'alarme de température est déclenchée à {eq['t_alarme']} °C.")
    p_panel = w.page_no
    docs.append(dict(writer=w, family="compresseur", type="manuel_technique", access="public", qa=[
        (f"Quelle est la pression de service maximale du compresseur {c} ?", p_carac, f"{eq['pression']} bar"),
        (f"Que signifie le voyant orange du compresseur {c} ?", p_panel, eq["orange"]),
        (f"Quel est le volume d'huile du {c} ?", p_carac, f"{eq['huile']} L"),
        (f"What is the free air delivery of compressor {c}?", p_carac, f"{eq['debit']} m3/min"),
    ], figure=dict(page=p_panel, label="panneau de commande", lit=None)))

    w = Writer(f"Maintenance préventive {c}", f"{c}_maintenance_preventive", "2.0", "technicien")
    w.h1(f"Procédure de maintenance préventive — compresseur {c}")
    w.p("Consigner le compresseur, purger le réseau et attendre le refroidissement (< 40 °C) avant intervention.")
    rows = [
        ["Purge des condensats", "quotidienne", "purgeur automatique à vérifier"],
        ["Remplacement filtre à air", f"{eq['filtre_air']} h", "ou si delta P > 50 mbar"],
        ["Remplacement séparateur huile", f"{eq['separateur']} h", "contrôler delta P séparateur"],
        ["Vidange huile", "4000 h", f"{eq['huile']} L d'huile synthétique"],
    ]
    if eq["courroie"]:
        rows.append(["Tension courroie", "500 h", f"flèche {eq['courroie']} N"])
    w.table(["Opération", "Périodicité", "Remarque"], rows, [200, 120, 170])
    p_per = w.page_no
    qa = [
        (f"À quelle fréquence remplacer le filtre à air du compresseur {c} ?", p_per, f"{eq['filtre_air']} h"),
        (f"Quand remplacer le séparateur d'huile du {c} ?", p_per, f"{eq['separateur']} h"),
    ]
    if eq["courroie"]:
        qa.append((f"Quelle tension de courroie pour le compresseur {c} ?", p_per, f"{eq['courroie']} N"))
    docs.append(dict(writer=w, family="compresseur", type="maintenance_preventive", access="technicien", qa=qa))

    w = Writer(f"Dépannage {c}", f"{c}_guide_depannage", "2.3", "technicien")
    w.h1(f"Guide de dépannage — compresseur {c}")
    w.table(["Code", "Voyant", "Cause probable", "Action recommandée"], [
        [eq["code_orange"], "orange", eq["orange"], "inspecter, planifier intervention"],
        ["E02", "rouge", "rotation inversée", "contrôler l'ordre des phases"],
        ["E09", "rouge", f"température > {eq['t_max']} °C", "nettoyer refroidisseur, niveau huile"],
        ["E50", "orange", "maintenance échue", "réaliser l'entretien planifié"],
    ], [50, 50, 170, 220])
    p_codes = w.page_no
    w.h2("Surchauffe")
    w.p(f"En cas de surchauffe répétée du {c}, nettoyer l'échangeur thermique, vérifier le thermostat "
        f"de la vanne thermostatique et le niveau d'huile ({eq['huile']} L).")
    p_sur = w.page_no
    docs.append(dict(writer=w, family="compresseur", type="guide_depannage", access="technicien", qa=[
        (f"Que signifie le code {eq['code_orange']} sur le compresseur {c} ?", p_codes, eq["orange"]),
        (f"Que vérifier en cas de code E02 sur le {c} ?", p_codes, "phases"),
        (f"Que faire en cas de surchauffe répétée du compresseur {c} ?", p_sur, "échangeur"),
    ]))

    w = Writer(f"Fiabilité {c}", f"{c}_rapport_fiabilite", "1.1", "responsable")
    w.h1(f"Rapport de fiabilité — compresseur {c} (diffusion restreinte)")
    w.p(f"MTBF observé du compresseur {c} : {eq['mtbf']} heures. Taux de disponibilité : 97,{eq['mtbf'] % 10} %.")
    p_rel = w.page_no
    docs.append(dict(writer=w, family="compresseur", type="rapport_fiabilite", access="responsable", qa=[
        (f"Quel est le MTBF du compresseur {c} ?", p_rel, f"{eq['mtbf']} heures"),
    ]))
    return docs


def make_scanned(path: Path):
    """Remplacer un PDF par une version « scannée » (pages raster sans texte)."""
    src = fitz.open(path)
    out = fitz.open()
    for page in src:
        pix = page.get_pixmap(dpi=150)
        p = out.new_page(width=page.rect.width, height=page.rect.height)
        p.insert_image(p.rect, pixmap=pix)
    meta = src.metadata
    src.close()
    out.set_metadata(meta)
    out.save(path)
    out.close()


def make_photo(eq: dict, family: str, path: Path, rng: random.Random):
    """« Photo » synthétique d'un panneau avec le voyant orange allumé."""
    doc = fitz.open()
    page = doc.new_page(width=420, height=230)
    page.draw_rect(page.rect, fill=(0.35 + rng.random() * 0.2,) * 3)
    draw_panel(page, fitz.Rect(30, 30, 400, 200), eq, family, lit="ALARME")
    mat = fitz.Matrix(2, 2).prerotate(rng.uniform(-4, 4))
    page.get_pixmap(matrix=mat).save(path)
    doc.close()


def main():
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    catalog, qrels, photos = [], [], []
    for family, equipments, builder in (("pompe", PUMPS, pump_docs),
                                        ("compresseur", COMPRESSORS, compressor_docs)):
        sub = CORPUS_DIR / ("pompes" if family == "pompe" else "compresseurs")
        sub.mkdir(exist_ok=True)
        for eq in equipments:
            for d in builder(eq):
                w: Writer = d["writer"]
                path = sub / f"{w.doc_id}.pdf"
                n_pages = w.page_no
                w.save(path)
                scanned = w.doc_id == SCANNED_DOC
                if scanned:
                    make_scanned(path)
                catalog.append(dict(
                    doc_id=w.doc_id, title=w.title, path=path.relative_to(ROOT).as_posix(),
                    family=family, equipment_id=eq["code"], doc_type=d["type"],
                    version=w.version, access_level=d["access"], pages=n_pages,
                    scanned=scanned, synthetic=True, language="fr"))
                for q, page, expected in d["qa"]:
                    qrels.append(dict(id=f"Q{len(qrels) + 1:03d}", query=q, doc_id=w.doc_id,
                                      page=page, expected_answer=expected,
                                      access_level=d["access"], family=family,
                                      equipment_id=eq["code"]))
                if d.get("figure"):
                    photo = PHOTOS_DIR / f"photo_{eq['code']}_alarme.png"
                    make_photo(eq, family, photo, rng)
                    photos.append(dict(photo=photo.relative_to(ROOT).as_posix(),
                                       equipment_id=eq["code"], doc_id=w.doc_id,
                                       page=d["figure"]["page"], expected_meaning=eq["orange"],
                                       expected_code=eq["code_orange"]))
    # Document pédagogique de référence (Partie I du cahier des charges), non fictif
    paper = ROOT / "data" / "pdf" / "attention_is_all_you_need.pdf"
    if paper.is_file():
        catalog.append(dict(
            doc_id="attention_is_all_you_need", title="Attention Is All You Need (Vaswani et al., 2017)",
            path=paper.relative_to(ROOT).as_posix(), family="reference", equipment_id="",
            doc_type="article", version="arXiv v7", access_level="public",
            pages=fitz.open(paper).page_count, scanned=False, synthetic=False, language="en"))
    (CORPUS_DIR / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=1), encoding="utf-8")
    EVAL_DIR.mkdir(exist_ok=True)
    (EVAL_DIR / "qrels.json").write_text(json.dumps(qrels, ensure_ascii=False, indent=1), encoding="utf-8")
    (EVAL_DIR / "photos.json").write_text(json.dumps(photos, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(catalog)} documents, {len(qrels)} questions de référence, {len(photos)} photos")


if __name__ == "__main__":
    main()
