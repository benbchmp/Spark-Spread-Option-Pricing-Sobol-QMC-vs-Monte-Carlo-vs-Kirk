"""Write LaTeX tables (report/tables/*.tex) from the CSV outputs."""
from pathlib import Path

import pandas as pd

T, OUT = Path("outputs/tables"), Path("report/tables")


def to_tabular(df: pd.DataFrame, fmt: dict) -> str:
    """Booktabs tabular; fmt maps column -> format string."""
    head = " & ".join(c.replace("_", r"\_") for c in df.columns) + r" \\"
    body = [" & ".join(fmt.get(c, "{}").format(v) if pd.notna(v) else "--" for c, v in row.items())
            .replace("_", r"\_") + r" \\" for _, row in df.iterrows()]
    return "\n".join([r"\begin{tabular}{" + "l" * 2 + "r" * (len(df.columns) - 2) + "}", r"\toprule",
                      head, r"\midrule", *body, r"\bottomrule", r"\end{tabular}"])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(T / "pricing_summary.csv")[["model", "product", "price", "stderr"]]
    (OUT / "pricing.tex").write_text(to_tabular(s, {"price": "{:.4f}", "stderr": "{:.4f}"}), encoding="utf-8")
    for m in ("black76", "heston"):
        c = pd.read_csv(T / f"convergence_summary_{m}.csv").drop_duplicates(["product", "method"])
        c = c[["product", "method", "slope", "n_for_target", "seconds_for_target"]]
        (OUT / f"convergence_{m}.tex").write_text(
            to_tabular(c, {"slope": "{:.2f}", "n_for_target": "{:,.0f}", "seconds_for_target": "{:.2f}"}),
            encoding="utf-8")
    k = pd.read_csv(T / "kirk_validity.csv")
    k = k.pivot_table(index=["maturity", "rho"], columns="strike", values="rel_error").reset_index()
    k.columns = [str(c) for c in k.columns]
    (OUT / "kirk.tex").write_text(to_tabular(k, {c: "{:.2%}" for c in k.columns[2:]}).replace("%", r"\%"),
                                  encoding="utf-8")
    h = pd.read_csv(T / "heston_calibration.csv")
    keep = [c for c in ("market", "status", "kappa", "kappa_se", "xi", "xi_se") if c in h.columns]
    (OUT / "heston_calibration.tex").write_text(
        to_tabular(h[keep], {c: "{:.2f}" for c in keep[2:]}), encoding="utf-8")


if __name__ == "__main__":
    main()
