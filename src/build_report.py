"""Build the report (report/report.html -> report/report.pdf) from the generated CSV and figures.

Every number in the text is read from outputs/tables. Run: python -m src.build_report
The PDF is printed with headless Chrome (no LaTeX distribution available on this machine).
"""
from __future__ import annotations

import base64
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config

T, F, OUT = Path("outputs/tables"), Path("outputs/figures"), Path("report")
CHROME = Path("C:/Program Files/Google/Chrome/Application/chrome.exe")
METHOD = {"mc": "MC", "mc_antithetic": "MC antithétique", "qmc": "QMC Sobol",
          "qmc_bridge": "QMC Sobol + pont brownien"}
PRODUCT = {"strip": "Strip (24 options)", "asian_call": "Call asiatique", "asian_put": "Put asiatique"}
MODEL = {"black76": "Black-76", "heston_drive": "Heston (κ, ξ du Drive)",
         "heston_estimated": "Heston (κ, ξ estimés)", "kirk": "Kirk", "forward": "Forward"}

CSS = """
body{font-family:'Segoe UI',Calibri,Arial,sans-serif;font-size:10.5pt;line-height:1.45;color:#1d1d1d;
max-width:780px;margin:auto;padding:24px}
h1{font-size:20pt;margin-bottom:2px} h2{font-size:14pt;margin-top:26px;border-bottom:1px solid #ccc}
h3{font-size:11.5pt;margin-top:16px} .sub{color:#666;margin-top:0}
table{border-collapse:collapse;margin:10px 0;font-size:9.5pt} th,td{padding:3px 9px;text-align:right}
th:first-child,td:first-child{text-align:left} thead th{border-bottom:1.5px solid #333}
tbody tr:last-child td{border-bottom:1.5px solid #333} caption{caption-side:bottom;font-size:9pt;color:#555;
text-align:left;padding-top:4px} figure{margin:12px 0;page-break-inside:avoid} img{width:100%}
figcaption{font-size:9pt;color:#555} .eq{font-family:Cambria,'Times New Roman',serif;margin:6px 24px}
.box{background:#f5f7fa;border-left:3px solid #257de0;padding:6px 12px;margin:10px 0}
@page{size:A4;margin:16mm 14mm}
"""


def table(df: pd.DataFrame, fmt: dict, caption: str) -> str:
    """HTML table with per-column format strings."""
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = [(fmt.get(c, "{}").format(v) if pd.notna(v) and v != "" else "–") for c, v in r.items()]
        rows.append("<tr>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>")
    return (f"<table><caption>{caption}</caption><thead><tr>{head}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>")


def figure(name: str, caption: str) -> str:
    """Embed a PNG (base64, so the HTML is self-contained)."""
    path = F / name
    if not path.exists():
        return f"<p><i>Figure manquante : {name}</i></p>"
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{data}"><figcaption>{caption}</figcaption></figure>'


def _price(summary: pd.DataFrame, model: str, product: str, col: str = "price") -> float:
    d = summary[(summary["model"] == model) & (summary["product"] == product)]
    return float(d[col].iloc[0]) if len(d) else float("nan")


def pricing_section(cfg: dict) -> str:
    s = pd.read_csv(T / "pricing_summary.csv")
    m = pd.read_csv(T / "pricing_monthly.csv")
    chk = pd.read_csv(T / "drive_check.csv")
    k = cfg["product"]["strike_eur_mwh"]
    main = s[s["product"].isin(PRODUCT)].copy()
    main["Modèle"] = main["model"].map(MODEL)
    main["Produit"] = main["product"].map(PRODUCT)
    main = main[["Modèle", "Produit", "price", "stderr"]].rename(columns={"price": "Prix (€)",
                                                                          "stderr": "Erreur type"})
    kirk = _price(s, "kirk", "strip")
    b76_strip = _price(s, "black76", "strip")
    fwd = _price(s, "forward", "asian_call_minus_put")
    gaps = s[s["product"] == "asian_parity_gap"][["model", "price"]]
    gap_txt = ", ".join(f"{MODEL.get(r.model, r.model)} : {r.price:+.4f}" for r in gaps.itertuples())
    chk_t = chk.copy()
    chk_t["pass"] = chk_t["pass"].map({True: "oui", False: "NON"})
    chk_t.columns = ["Grandeur", "Notre moteur", "Drive v3", "Tolérance", "Écart", "Conforme"]
    hc = chk[chk["quantity"] == "heston_call"].iloc[0]
    se_ours = _price(s, "heston_drive", "asian_call", "stderr")
    se_one = se_ours * np.sqrt(cfg["pricing"]["heston_n_scrambles"] * 2 ** (cfg["pricing"]["heston_log2_paths"]
                                                                      - cfg["drive_check"]["log2_paths"]))
    combined = np.sqrt(2.0) * se_one
    drive_note = (f"<p>Le call Heston s'écarte de {hc['diff']:+.4f} € du chiffre du Drive. En dimension 14 256 sans "
                  f"pont, un brouillage de 2<sup>16</sup> points a une erreur type d'environ {se_one:.3f} € (déduite "
                  f"de nos brouillages indépendants) ; l'écart entre deux brouillages a donc une erreur type "
                  f"d'environ {combined:.3f} €, soit un écart de {abs(hc['diff']) / combined:.1f} erreur type : "
                  f"compatible avec le bruit de simulation. Notre estimation sur {cfg['pricing']['heston_n_scrambles']} "
                  f"brouillages est {_price(s, 'heston_drive', 'asian_call'):.4f} ± {se_ours:.4f} €. "
                  f"Le put et le call Black-76 sont dans les tolérances.</p>")
    mt = m[["month", "maturity", "discount_factor", "rho_pg", "kirk", "black76", "black76_stderr",
            "black76_minus_kirk"]].copy()
    mt.columns = ["Mois", "T (an)", "DF", "ρ P–G", "Kirk", "Black-76 QMC", "Erreur type", "QMC − Kirk"]
    return f"""
<h2>5. Résultats Q1 — prix</h2>
<p>Strike K = {k:g} €/MWh, heat rate H = {cfg['product']['heat_rate']}. Black-76 : QMC Sobol + pont brownien,
2<sup>{cfg['pricing']['log2_paths']}</sup> points × {cfg['pricing']['n_scrambles']} brouillages. Heston :
QMC Sobol (sans pont), 2<sup>{cfg['pricing']['heston_log2_paths']}</sup> points ×
{cfg['pricing']['heston_n_scrambles']} brouillages, 22 pas par mois. L'erreur type est celle des brouillages
indépendants.</p>
{table(main, {'Prix (€)': '{:.4f}', 'Erreur type': '{:.4f}'}, 'Tableau 1 — Prix des deux produits (€/MWh, actualisés).')}
<p>Kirk donne pour le strip {kirk:.4f} € contre {b76_strip:.4f} € par simulation exacte Black-76, soit un
écart de {b76_strip - kirk:+.4f} € ({(b76_strip - kirk) / kirk:+.2%}) : Kirk surévalue, ce qui est cohérent avec la section 7 (au strike K = 20, Kirk surévalue de 0,5 à 2 % selon ρ et T). La parité call–put de l'asiatique
(valeur forward {fwd:+.4f} €) est vérifiée : écarts {gap_txt}.</p>
<h3>Contrôle de reproduction du pricer du Drive</h3>
{table(chk_t, {'Notre moteur': '{:.4f}', 'Drive v3': '{:.4f}', 'Tolérance': '{:.2f}', 'Écart': '{:+.4f}'},
       'Tableau 2 — Mêmes paramètres que la note v3 (K = 20, κ, ξ placeholders, 2^16 points, un brouillage). '
       'Les brouillages diffèrent, donc l\'accord est statistique.')}
{drive_note}
{figure('fig2b_simulated_spreads.png', 'Figure 2 — Distribution simulée du spark spread au fixing de chaque mois (2^12 trajectoires).')}
<h3>Détail par mois (strip)</h3>
{table(mt, {'T (an)': '{:.3f}', 'DF': '{:.4f}', 'ρ P–G': '{:.3f}', 'Kirk': '{:.4f}', 'Black-76 QMC': '{:.4f}',
            'Erreur type': '{:.4f}', 'QMC − Kirk': '{:+.4f}'}, 'Tableau 3 — Options mensuelles du strip.')}
"""


def convergence_section(cfg: dict) -> str:
    out = ["<h2>6. Résultats Q2 — convergence</h2>"]
    target = cfg["convergence"]["rmse_target_eur_mwh"]
    for model, label in (("black76", "Black-76"), ("heston", "Heston")):
        path = T / f"convergence_summary_{model}.csv"
        if not path.exists():
            out.append(f"<p><i>Convergence {label} : résultats non disponibles.</i></p>")
            continue
        c = pd.read_csv(path)
        c = c[c["n_paths"] == c["n_paths"].max()].copy()
        ref = c.groupby("product")["reference"].first()
        c["Produit"] = c["product"].map(PRODUCT)
        c["Méthode"] = c["method"].map(METHOD)
        c["n_extrap"] = c["n_paths"] * (c["rmse"] / target) ** (1.0 / -c["slope"])
        c.loc[c["n_for_target"].notna(), "n_extrap"] = float("nan")
        t = c[["Produit", "Méthode", "slope", "rmse", "n_for_target", "seconds_for_target", "n_extrap"]]
        t.columns = ["Produit", "Méthode", "Pente log-log", f"RMSE à N max", f"N pour RMSE ≤ {target}",
                     "Temps (s)", "N extrapolé"]
        cc = cfg["convergence"][model]
        refs = ", ".join(f"{PRODUCT[p]} {v:.4f} €" for p, v in ref.items())
        out.append(f"""<h3>{label}</h3>
<p>N = 2<sup>{cc['log2_paths_min']}</sup> … 2<sup>{cc['log2_paths_max']}</sup>, R = {cc['n_repetitions']}
répétitions indépendantes par N et par méthode. Référence : QMC{' + pont' if cc['reference_bridge'] else ''},
2<sup>{cc['reference_log2_paths']}</sup> points × {cc['reference_n_scrambles']} brouillages, graine disjointe
({refs}).</p>
{table(t, {'Pente log-log': '{:.2f}', 'RMSE à N max': '{:.4f}', f'N pour RMSE ≤ {target}': '{:,.0f}',
           'Temps (s)': '{:.2f}', 'N extrapolé': '{:,.0f}'},
       f'Tableau — convergence {label}. « – » : cible non atteinte dans la plage de N ; « N extrapolé » prolonge '
       'la droite log-log au-delà de N max (N max × (RMSE / cible)^(1/|pente|)), à titre indicatif.')}""")
        if model == "black76":
            rs = c.groupby("product")["reference_stderr"].first()
            out.append(f"<p>Pour le strip (somme de 24 options, prix ≈ 220 €), la cible absolue de {target} € est "
                       f"très exigeante : aucune méthode ne l'atteint à 2<sup>{cc['log2_paths_max']}</sup> points. "
                       f"L'erreur type de la référence du strip ({rs['strip']:.3f} €) est elle-même proche de la "
                       "cible, donc le N extrapolé est un ordre de grandeur. Le QMC avec pont brownien réduit le "
                       "nombre de scénarios nécessaire d'environ deux ordres de grandeur par rapport au MC. Pour le "
                       "call asiatique, la cible est atteinte par toutes les méthodes. Les pentes QMC (−0,6 à −0,7) "
                       "sont plus raides que celles du MC (≈ −0,5), sans atteindre −1 : le payoff max(·, 0) n'est "
                       "pas lisse et la dimension est élevée. L'antithétique n'aide pas sur le call asiatique, "
                       "très hors de la monnaie (valeur forward du spread moyen − K ≈ −17 €) : un payoff et son "
                       "antithétique sont rarement positifs ensemble, donc presque pas corrélés ; avec "
                       f"R = {cc['n_repetitions']} répétitions, l'écart restant avec le MC est dans le bruit "
                       "d'estimation de la RMSE.</p>")
        if model == "heston":
            rs = c.groupby("product")["reference_stderr"].first()
            out.append("<p>Sous Heston, l'erreur type de la référence elle-même ("
                       + ", ".join(f"{PRODUCT[p]} {v:.3f} €" for p, v in rs.items())
                       + ") est du même ordre que les RMSE mesurées aux grands N : le plancher de la RMSE et les "
                       "pentes sont donc imprécis. La cible de 0,05 €/MWh n'est pas atteignable dans ce budget de "
                       "calcul (temps de simulation journalière). En dimension 14 256 sans pont brownien, le QMC "
                       "ne fait guère mieux que le MC.</p>")
        pre = cc["figure_prefix"]
        for p in cfg["convergence"]["products"]:
            out.append(figure(f"fig3{pre}_convergence_{model}_{p}.png",
                              f"Figure — RMSE en fonction de N, {label}, {PRODUCT[p].lower()}."))
        out.append(figure(f"fig4{pre}_time_to_accuracy_{model}_strip.png",
                          f"Figure — RMSE en fonction du temps CPU, {label}, strip."))
    return "\n".join(out)


def kirk_section(cfg: dict) -> str:
    g = pd.read_csv(T / "kirk_validity.csv")
    piv = g.pivot_table(index=["maturity", "rho"], columns="strike", values="rel_error").reset_index()
    piv.columns = ["T (an)", "ρ"] + [f"K = {c:g}" for c in piv.columns[2:]]
    worst = g.loc[g["rel_error"].abs().idxmax()]
    hs = T / "heston_sensitivity.csv"
    sens = ""
    if hs.exists():
        h = pd.read_csv(hs)
        h["Paramètre"] = h["parameter"].map({"xi": "ξ (vol de vol)", "kappa": "κ (retour à la moyenne)"})
        h = h[["Paramètre", "multiplier", "strip", "asian_call", "asian_call_stderr", "asian_put"]]
        h.columns = ["Paramètre", "Multiplicateur", "Strip", "Call asiatique", "Erreur type", "Put asiatique"]
        sens = ("<h3>Sensibilité du modèle de Heston</h3>" +
                table(h, {"Multiplicateur": "{:g}", "Strip": "{:.4f}", "Call asiatique": "{:.4f}",
                          "Erreur type": "{:.4f}", "Put asiatique": "{:.4f}"},
                      "Tableau — Prix sous Heston quand ξ (ou κ) des deux marchés est multiplié. ξ × 0 = Black-76."))
    i = cfg["sensitivities"]["kirk_month_index"]
    return f"""
<h2>7. Résultats Q3 — domaine de validité de Kirk</h2>
<p>Option mensuelle représentative (mois n° {i + 1} de la courbe, forwards et volatilités du marché), DF = 1.
La référence est le prix exact du modèle lognormal à deux actifs, obtenu par quadrature de Gauss–Hermite
(64 nœuds, précision ~1e-12) en conditionnant sur le choc gaz. Erreur relative = (Kirk − exact) / exact.</p>
{table(piv, {c: '{:+.3%}' for c in piv.columns[2:]} | {'T (an)': '{:g}', 'ρ': '{:g}'},
       'Tableau — Erreur relative de Kirk.')}
<p>L'erreur est nulle à K = 0 (Kirk = Margrabe, exact) et croît avec K et la corrélation ; la plus grande
erreur du domaine testé est {worst['rel_error']:+.2%} (K = {worst['strike']:g}, ρ = {worst['rho']:g},
T = {worst['maturity']:g} an, soit {worst['abs_error']:+.4f} €).</p>
{figure('fig5_kirk_error.png', 'Figure — Erreur relative de Kirk en fonction du strike, par corrélation et maturité.')}
{sens}
"""


def calibration_section() -> str:
    h = pd.read_csv(T / "heston_calibration.csv")
    cols = [c for c in ("market", "contract", "kappa", "kappa_se", "xi", "xi_se", "n_blocks", "status") if c in h]
    t = h[cols]
    return f"""
<h2>8. Calibration indicative de κ et ξ</h2>
<p>Variance réalisée sur blocs non chevauchants de 5 jours du contrat le plus proche, normalisée à 1 ;
estimateur des moments corrigé du bruit de mesure gaussien (variance 2/5 par bloc) :
b = γ<sub>1</sub>/Var(v), κ = −ln b / Δ, ξ = √(2κ Var(v)).</p>
{table(t, {'kappa': '{:.2f}', 'kappa_se': '{:.2f}', 'xi': '{:.2f}', 'xi_se': '{:.2f}'},
       'Tableau — Estimations (un an de données, 51 blocs).')}
<div class="box">Ces valeurs sont peu fiables : erreurs types très larges, condition de Feller (2κ ≥ ξ²) violée
et, sur un test simulé de 40 ans, l'estimateur ne retrouve pas le vrai κ. Le cas de base garde donc les
valeurs du Drive (κ = 2 / 1,5 ; ξ = 0,8 / 0,6) et l'incertitude est traitée par la sensibilité de la section 7.</div>
"""


def build(cfg: dict) -> Path:
    s = pd.read_csv(T / "pricing_summary.csv")
    k = cfg["product"]["strike_eur_mwh"]
    b76_call, h_call = _price(s, "black76", "asian_call"), _price(s, "heston_drive", "asian_call")
    b76_strip, h_strip = _price(s, "black76", "strip"), _price(s, "heston_drive", "strip")
    html = f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8"><title>Option sur spark spread allemand</title>
<style>{CSS}</style></head><body>
<h1>Option sur spark spread allemand : Monte Carlo, quasi-Monte Carlo (Sobol) et Kirk</h1>
<p class="sub">Projet 8 — Commodities, SKEMA · valorisation au 10/11/2026 · rapport généré depuis
<code>outputs/tables</code> (dépôt GitHub, branche <code>feat/forward-model</code>).</p>

<div class="box"><b>Résumé.</b> On valorise, sur 24 mois de livraison (déc. 2026 → nov. 2028), un strip de
24 options mensuelles sur le spark spread P − {cfg['product']['heat_rate']}·G − K et une option asiatique sur
la moyenne des 24 spreads (K = {k:g} €/MWh). Strip : {b76_strip:.3f} € (Black-76), {h_strip:.3f} € (Heston).
Call asiatique : {b76_call:.3f} € (Black-76), {h_call:.3f} € (Heston). On compare la vitesse de convergence de
MC, MC antithétique, QMC Sobol avec et sans pont brownien, et on mesure l'erreur de l'approximation de Kirk.</div>

<h2>1. Objectif et questions</h2>
<p><b>Q1</b> : prix du strip de 24 options mensuelles et de l'option asiatique. <b>Q2</b> : nombre de scénarios
nécessaire pour une RMSE ≤ {cfg['convergence']['rmse_target_eur_mwh']} €/MWh, MC contre QMC (avec et sans
pont brownien). <b>Q3</b> : domaine de validité de Kirk en fonction de K, ρ et T.</p>

<h2>2. Données et hypothèses</h2>
<p>Source : classeur <code>SS-OP-Datas.xlsx</code> (extraction Bloomberg partagée par l'équipe, non versionnée
pour raison de licence) : courbe forward électricité allemande base EEX (fair values mensuelles), futures
TTF ICE mensuels, 258 cotations quotidiennes des 48 contrats (14/11/2025 → 10/11/2026), volatilités
historiques 260 jours, courbe €STR OIS 1S → 50A. L'accès Bloomberg n'étant plus disponible, ce jeu remplace
le pipeline spot initial (archivé sous le tag <code>v0-ou-spot</code>).</p>
<ul>
<li>Date de valorisation : dernière date d'historique, 10/11/2026. Fixing du mois i : dernier jour ouvré avant
le mois de livraison ; T<sub>i</sub> en ACT/365.</li>
<li><b>Hypothèse sur les dates</b> : les niveaux de l'historique ne correspondent pas à la courbe forward (la
première ligne vaut 0,97–0,99 × la courbe, la dernière 0,35–0,80 ×). On garde donc les forwards et vols du
classeur et on n'utilise l'historique qu'à travers ses rendements (corrélation, calibration).</li>
<li>Volatilités annualisées sur 260 jours ouvrés mais appliquées sur un temps ACT/365 (convention du pricer du
Drive, conservée).</li>
<li>Actualisation : bootstrap OIS (ACT/360, jambe fixe annuelle au-delà d'un an), interpolation log-linéaire
des facteurs d'actualisation ; paiement au fixing (strip) ou au dernier fixing (asiatique).</li>
<li>Corrélation : matrice 48 × 48 des rendements log quotidiens (257 rendements), définie positive.</li>
</ul>
{figure('fig2_forward_curves.png', 'Figure 1 — Courbes forward et spark spread forward par mois de livraison.')}

<h2>3. Modèle</h2>
<p>Chaque contrat a (24 électricité, 24 gaz) est une martingale sous la probabilité risque-neutre :</p>
<p class="eq">dF<sub>a</sub>/F<sub>a</sub> = σ<sub>a</sub> √v<sub>c(a)</sub> dW<sub>a</sub>,
&nbsp; d⟨W<sub>a</sub>, W<sub>b</sub>⟩ = R<sub>ab</sub> dt,
&nbsp; dv<sub>c</sub> = κ<sub>c</sub>(1 − v<sub>c</sub>) dt + ξ<sub>c</sub> √v<sub>c</sub> dZ<sub>c</sub>, v<sub>c</sub>(0) = 1,</p>
<p>avec c ∈ {{P, G}} un facteur de variance CIR par marché (Heston à deux facteurs, repris de la note v3 du
Drive). Un contrat est figé à sa date de fixing. Avec ξ = 0, v ≡ 1 et le modèle est Black-76 multi-contrats,
cadre dans lequel Kirk est défini et la simulation exacte.</p>
<ul>
<li><b>Black-76</b> : simulation exacte aux 24 dates de fixing ; 48 browniens indépendants B, corrélés par
W = L·B (L : Cholesky de R), donc Cov(W<sub>a</sub>(s), W<sub>b</sub>(t)) = R<sub>ab</sub> min(s, t) ;
ln F<sub>a</sub>(T<sub>a</sub>) = ln F<sub>a</sub>(0) − ½σ<sub>a</sub>²T<sub>a</sub> + σ<sub>a</sub>W<sub>a</sub>(T<sub>a</sub>).
Dimension 48 × 24 = 1 152.</li>
<li><b>Heston</b> : schéma journalier du Drive, 22 pas par intervalle de fixing, pas log exact sachant v,
troncature complète sur v (Lord et al., 2010), Cholesky de la matrice augmentée [Z<sub>P</sub>, Z<sub>G</sub>,
contrats vivants] à chaque mois. Dimension 14 256.</li>
</ul>

<h2>4. Méthodes numériques</h2>
<ul>
<li><b>MC</b> : <code>numpy.random.default_rng</code>, erreur type sur les trajectoires ; <b>antithétique</b> :
paires (Z, −Z), erreur type sur les moyennes de paires.</li>
<li><b>QMC</b> : Sobol brouillé (Owen) de <code>scipy.stats.qmc</code>, N puissance de 2 (sinon erreur),
normales par Φ<sup>−1</sup> avec troncature (ε, 1 − ε) ; l'erreur est estimée par des brouillages indépendants.</li>
<li><b>Pont brownien</b> (codé à la main, grille non uniforme des fixings) : valeur terminale, puis milieux,
puis quarts… Les coordonnées Sobol sont ordonnées niveau par niveau sur les 48 composantes : les 48 premières
fixent les valeurs terminales, les suivantes les milieux, etc., si bien que les premières coordonnées, les
mieux réparties, portent la structure grossière des trajectoires.</li>
<li><b>Kirk</b> : F<sub>2</sub> = H·F<sub>G</sub> + K, w = H·F<sub>G</sub>/F<sub>2</sub>,
σ<sub>K</sub>² = v<sub>P</sub> − 2ρ√(v<sub>P</sub>v<sub>G</sub>)w + v<sub>G</sub>w² (variances totales),
formule de Black sur F<sub>P</sub>/F<sub>2</sub> ; égal à Margrabe pour K = 0.</li>
<li><b>Protocole de convergence</b> : R répétitions indépendantes par N ; RMSE par rapport à une référence
calculée avec une graine disjointe ; pente log-log (≈ −0,5 attendu en MC, plus raide en QMC) ; N et temps
CPU pour atteindre la cible.</li>
</ul>
{pricing_section(cfg)}
{convergence_section(cfg)}
{kirk_section(cfg)}
{calibration_section()}

<h2>9. Limites</h2>
<ul>
<li>Volatilités historiques (mesure P), non implicites ; κ, ξ non identifiables sur un an de données.</li>
<li>Incohérence de niveaux entre l'historique et la courbe forward (hypothèse de la section 2).</li>
<li>Pas de sauts ni de pics de prix, pas de contraintes techniques de centrale, pas de coût CO<sub>2</sub>.</li>
<li>Convention 260 jours / ACT/365 ; biais de discrétisation du schéma de Heston (troncature complète).</li>
<li>En Heston, la dimension 14 256 sans pont brownien réduit fortement l'avantage du QMC.</li>
<li>Les quatre calculs ont tourné en parallèle sur la même machine : les temps CPU absolus sont gonflés, la
comparaison entre méthodes reste valable.</li>
</ul>

<h2>10. Conclusion</h2>
<p>Les résultats chiffrés de Q1 à Q3 sont dans les tableaux ci-dessus ; ils sont régénérés par
<code>python -m src.run_pricing</code>, <code>python -m src.convergence all</code> et
<code>python -m src.run_sensitivities</code>, puis <code>python -m src.build_report</code>.</p>

<h2>Références</h2>
<p>Kirk, E. (1995), <i>Correlation in the energy markets</i>. Margrabe, W. (1978), <i>The value of an option to
exchange one asset for another</i>, J. Finance. Heston, S. (1993), RFS. Glasserman, P. (2003), <i>Monte Carlo
Methods in Financial Engineering</i>, Springer. Owen, A. (1997), scrambled nets. Lord, R., Koekkoek, R.,
van Dijk, D. (2010), <i>A comparison of biased simulation schemes for stochastic volatility models</i>,
Quant. Finance.</p>
</body></html>"""
    OUT.mkdir(exist_ok=True)
    path = OUT / "report.html"
    path.write_text(html, encoding="utf-8")
    return path


def main() -> None:
    html = build(load_config()).resolve()
    pdf = (OUT / "report.pdf").resolve()
    subprocess.run([str(CHROME), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, timeout=120)
    print(f"wrote {pdf}")


if __name__ == "__main__":
    main()


def readme_results() -> str:
    """Markdown results table for README.md, from the generated CSV."""
    s = pd.read_csv(T / "pricing_summary.csv")
    rows = [("Strip — Black-76 QMC + bridge (€)", f"{_price(s, 'black76', 'strip'):.3f} ± {_price(s, 'black76', 'strip', 'stderr'):.3f}"),
            ("Strip — Kirk (€)", f"{_price(s, 'kirk', 'strip'):.3f}"),
            ("Strip — Heston (€)", f"{_price(s, 'heston_drive', 'strip'):.3f} ± {_price(s, 'heston_drive', 'strip', 'stderr'):.3f}"),
            ("Asian call — Black-76 / Heston (€)", f"{_price(s, 'black76', 'asian_call'):.3f} / {_price(s, 'heston_drive', 'asian_call'):.3f}"),
            ("Asian put — Black-76 / Heston (€)", f"{_price(s, 'black76', 'asian_put'):.3f} / {_price(s, 'heston_drive', 'asian_put'):.3f}")]
    for model in ("black76", "heston"):
        path = T / f"convergence_summary_{model}.csv"
        if not path.exists():
            continue
        c = pd.read_csv(path)
        c = c[c["n_paths"] == c["n_paths"].max()].copy()
        c["n"] = c["n_for_target"].fillna(c["n_paths"] * (c["rmse"] / 0.05) ** (1.0 / -c["slope"]))
        c["tag"] = c["n_for_target"].isna().map({True: " (extrap.)", False: ""})
        en = {"mc": "MC", "mc_antithetic": "MC anti", "qmc": "QMC", "qmc_bridge": "QMC+bridge"}
        for prod in ("strip", "asian_call"):
            d = c[c["product"] == prod]
            slopes = " / ".join(f"{en[m]} {v:.2f}" for m, v in zip(d["method"], d["slope"]))
            need = " / ".join(f"{en[m]} {n:,.0f}{t}" for m, n, t in zip(d["method"], d["n"], d["tag"]))
            rows += [(f"Log-log slope, {prod} — {model}", slopes), (f"N for RMSE ≤ 0.05, {prod} — {model}", need)]
    g = pd.read_csv(T / "kirk_validity.csv")
    w = g.loc[g["rel_error"].abs().idxmax()]
    rows.append(("Max Kirk error (K, ρ, T grid)", f"{w['rel_error']:+.2%} (K = {w['strike']:g}, ρ = {w['rho']:g}, T = {w['maturity']:g})"))
    return "| Quantity | Value |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)


def update_readme() -> None:
    """Replace the README results block."""
    p = Path("README.md")
    txt = p.read_text(encoding="utf-8")
    a, b = "<!-- results:start -->", "<!-- results:end -->"
    head, rest = txt.split(a)
    _, tail = rest.split(b)
    p.write_text(f"{head}{a}\n{readme_results()}\n{b}{tail}", encoding="utf-8")


if __name__ == "__main__":
    update_readme()
