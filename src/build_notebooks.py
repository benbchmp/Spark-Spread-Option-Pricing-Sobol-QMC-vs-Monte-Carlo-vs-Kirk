"""Build the five thin notebooks that display the outputs of the src/ entry points.

Run: python -m src.build_notebooks, then execute them with nbconvert (see Task 14).
"""
from pathlib import Path

import nbformat as nbf

SETUP = ("import os\nif os.path.basename(os.getcwd()) == 'notebooks':\n    os.chdir('..')\n"
         "import pandas as pd\nfrom IPython.display import Image, display\n"
         "T, F = 'outputs/tables/', 'outputs/figures/'")

NOTEBOOKS = {
    "01_data.ipynb": [
        ("md", "# 01 — Données\nClasseur `SS-OP-Datas.xlsx` (non versionné). Forwards et vols du classeur, "
               "date de valorisation = dernière date d'historique ; l'historique ne sert qu'aux rendements "
               "(hypothèse D2 de la spec)."),
        ("code", SETUP),
        ("code", "from src.config import load_config\nfrom src.market import build_market\n"
                 "market, info = build_market(load_config())\n"
                 "print(f\"Valorisation : {info['valuation_date']:%d/%m/%Y}\")\n"
                 "print(f\"{market.n_months} mois : {market.labels[0]} -> {market.labels[-1]}, "
                 "T_24 = {market.fixing_times[-1]:.4f} an, DF(T_24) = {market.discount_factors[-1]:.6f}\")\n"
                 "print(f\"{len(info['returns'])} rendements journaliers, min valeur propre de R = "
                 "{info['min_eigenvalue']:.6f}, réparée : {info['repaired']}\")"),
        ("code", "display(Image(F + 'fig2_forward_curves.png'))"),
        ("md", "Contexte historique (ancien jeu Bloomberg spot, archivé sous le tag `v0-ou-spot`) :"),
        ("code", "display(Image(F + 'fig1_series_seasonality.png'))"),
    ],
    "02_calibration.ipynb": [
        ("md", "# 02 — Calibration\nR : corrélation des rendements des 48 contrats. κ, ξ : estimateur des "
               "moments sur variance réalisée hebdomadaire (indicatif ; le cas de base garde les valeurs du Drive)."),
        ("code", SETUP),
        ("code", "pd.read_csv(T + 'heston_calibration.csv')"),
    ],
    "03_pricing.ipynb": [
        ("md", "# 03 — Prix (Q1)\nRégénérer : `python -m src.run_pricing`."),
        ("code", SETUP),
        ("code", "pd.read_csv(T + 'pricing_summary.csv')"),
        ("code", "pd.read_csv(T + 'pricing_monthly.csv')"),
        ("code", "pd.read_csv(T + 'drive_check.csv')"),
        ("code", "display(Image(F + 'fig2b_simulated_spreads.png'))"),
    ],
    "04_convergence.ipynb": [
        ("md", "# 04 — Convergence (Q2)\nRégénérer : `python -m src.convergence all`."),
        ("code", SETUP),
        ("code", "cols = ['product', 'method', 'slope', 'n_for_target', 'seconds_for_target']\n"
                 "for m in ('black76', 'heston'):\n"
                 "    display(pd.read_csv(T + f'convergence_summary_{m}.csv').drop_duplicates(['product', 'method'])[cols])"),
        ("code", "for name in ('fig3_convergence_black76_strip', 'fig3_convergence_black76_asian_call',\n"
                 "             'fig4_time_to_accuracy_black76_strip', 'fig3b_convergence_heston_asian_call'):\n"
                 "    display(Image(F + name + '.png'))"),
    ],
    "05_sensitivities.ipynb": [
        ("md", "# 05 — Validité de Kirk et sensibilités (Q3)\nRégénérer : `python -m src.run_sensitivities`."),
        ("code", SETUP),
        ("code", "g = pd.read_csv(T + 'kirk_validity.csv')\n"
                 "g.pivot_table(index=['maturity', 'rho'], columns='strike', values='rel_error').round(4)"),
        ("code", "display(Image(F + 'fig5_kirk_error.png'))"),
        ("code", "pd.read_csv(T + 'heston_sensitivity.csv')"),
    ],
}


def build(folder: str = "notebooks") -> None:
    for name, cells in NOTEBOOKS.items():
        nb = nbf.v4.new_notebook()
        nb.cells = [nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
                    for kind, src in cells]
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, Path(folder) / name)


if __name__ == "__main__":
    build()
