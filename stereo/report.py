"""Build tables (markdown) from the saved CSVs and render the report PDF.

Every number in the report comes from outputs/*.csv / outputs/summary.json through placeholders
in report/report_template.md:
  {{s:key:fmt}}                 value from summary.json
  {{r:config:column:fmt}}       value from results.csv
  {{g:config:region:column:fmt}} value from results_regions.csv
  {{h:d:column:fmt}}            value from hand_calculation.csv (row with d_px == d)
  {{table:name}}                a markdown table generated from the CSVs
An unresolved placeholder aborts the build.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd

MAIN_COLS = {
    "config": "Configuration",
    "window": "Win",
    "runtime_s": "Runtime [s]",
    "coverage_pct": "Coverage [%]",
    "mae_px": "MAE [px]",
    "bad2_acc_pct": "Bad>2 acc. [%]",
    "bad2_all_pct": "Bad>2 all [%]",
    "depth_mae_m": "Depth MAE [m]",
}


REGION_REPORT_CONFIGS = ["Own-SAD-w11", "Own-ZSAD-w5", "Own-ZSAD-w11", "Own-ZSAD-w11+LR",
                         "CV-BM-w11", "CV-SGBM-w5", "CV-SGBM-w11"]


def results_table(res: pd.DataFrame) -> str:
    t = res[list(MAIN_COLS)].rename(columns=MAIN_COLS).copy()
    fmts = {"Runtime [s]": "{:.3f}", "Coverage [%]": "{:.2f}", "MAE [px]": "{:.3f}",
            "Bad>2 acc. [%]": "{:.2f}", "Bad>2 all [%]": "{:.2f}", "Depth MAE [m]": "{:.4f}"}
    for c, f in fmts.items():
        t[c] = t[c].map(f.format)
    return t.to_markdown(index=False, disable_numparse=True, colalign=["left"] + ["right"] * (len(t.columns) - 1))


def region_table(reg: pd.DataFrame, configs: list[str]) -> str:
    sub = reg[reg.config.isin(configs)]
    p = sub.pivot(index="config", columns="region", values=["coverage_pct", "bad2_acc_pct", "bad2_all_pct"])
    p = p.reindex(configs)
    rows = []
    for cfg, r in p.iterrows():
        rows.append({"Configuration": cfg,
                     "Map: cov [%]": f"{r[('coverage_pct', 'textured_map')]:.1f}",
                     "Map: bad>2 all [%]": f"{r[('bad2_all_pct', 'textured_map')]:.1f}",
                     "Chair back: cov [%]": f"{r[('coverage_pct', 'chair_back')]:.1f}",
                     "Chair back: bad>2 all [%]": f"{r[('bad2_all_pct', 'chair_back')]:.1f}"})
    return pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True, colalign=["left", "right", "right", "right", "right"])


def hand_table(hand: pd.DataFrame) -> str:
    rows = []
    for _, r in hand.iterrows():
        rows.append({"d [px]": f"{r.d_px:.0f}", "Z = fB/d [m]": f"{r.Z_m:.3f}",
                     "dZ ~ Z^2/(fB) [m]": f"±{r.dZ_first_order_m:.3f}",
                     "Z(d+1) [m]": f"{r.Z_at_d_plus_1_m:.3f} ({r.err_d_plus_1_m:+.3f})",
                     "Z(d-1) [m]": f"{r.Z_at_d_minus_1_m:.3f} ({r.err_d_minus_1_m:+.3f})",
                     "rel. err [%]": f"{r.rel_err_first_order_pct:.2f}"})
    return pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True, colalign=["right"] * 6)


def params_table(params: pd.DataFrame) -> str:
    rows = []
    for _, r in params.iterrows():
        p = json.loads(r.params)
        rows.append({"Configuration": r.config,
                     "Parameters": ", ".join(f"{k}={v}" for k, v in p.items())})
    return pd.DataFrame(rows).to_markdown(index=False)


def load_tables(out: Path) -> dict:
    res = pd.read_csv(out / "results.csv")
    reg = pd.read_csv(out / "results_regions.csv")
    hand = pd.read_csv(out / "hand_calculation.csv")
    params = pd.read_csv(out / "parameters.csv")
    summary = json.loads((out / "summary.json").read_text())
    return dict(res=res, reg=reg, hand=hand, params=params, summary=summary)


def write_markdown_tables(out: Path) -> dict:
    T = load_tables(out)
    tables = {
        "results": results_table(T["res"]),
        "regions": region_table(T["reg"], list(T["res"].config)),
        "regions_short": region_table(T["reg"], REGION_REPORT_CONFIGS),
        "hand": hand_table(T["hand"]),
        "params": params_table(T["params"]),
    }
    (out / "results.md").write_text(
        "# Results (generated from outputs/results.csv)\n\n" + tables["results"] + "\n\n"
        "## Per-region results (outputs/results_regions.csv)\n\n" + tables["regions"] + "\n\n"
        "## Hand calculation (outputs/hand_calculation.csv)\n\n" + tables["hand"] + "\n\n"
        "## Parameters (outputs/parameters.csv)\n\n" + tables["params"] + "\n")
    return {**T, "tables": tables}


def fill(template: str, T: dict) -> str:
    res = T["res"].set_index("config")
    reg = T["reg"].set_index(["config", "region"])
    hand = T["hand"].set_index("d_px", drop=False)
    s = T["summary"]

    def fmt(v, f):
        return format(v, f) if f else str(v)

    def repl(m):
        parts = m.group(1).split(":")
        kind = parts[0]
        if kind == "table":
            return T["tables"][parts[1]]
        if kind == "s":  # nested keys allowed: {{s:clouds:CV-SGBM-w5:n_points}}
            v, rest = s, parts[1:]
            while rest and isinstance(v, dict):
                v, rest = v[rest[0]], rest[1:]
            return fmt(v, rest[0] if rest else "")
        if kind == "r":
            return fmt(res.loc[parts[1], parts[2]], parts[3] if len(parts) > 3 else "")
        if kind == "g":
            return fmt(reg.loc[(parts[1], parts[2]), parts[3]], parts[4] if len(parts) > 4 else "")
        if kind == "h":
            return fmt(hand.loc[float(parts[1]), parts[2]], parts[3] if len(parts) > 3 else "")
        raise KeyError(m.group(0))

    filled = re.sub(r"\{\{([^{}]+)\}\}", repl, template)
    left = re.findall(r"\{\{[^{}]+\}\}", filled)
    if left:
        raise RuntimeError(f"unresolved placeholders: {left}")
    return filled


def update_readme(readme: Path, table: str) -> None:
    txt = readme.read_text()
    a, b = "<!-- RESULTS_TABLE_START -->", "<!-- RESULTS_TABLE_END -->"
    if a in txt and b in txt:
        pre, rest = txt.split(a, 1)
        _, post = rest.split(b, 1)
        readme.write_text(pre + a + "\n" + table + "\n" + b + post)
        print(f"[readme] results table updated in {readme}")


def find_chrome() -> str | None:
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        p = shutil.which(name)
        if p:
            return p
    return None


def build(root: Path) -> Path:
    out = root / "outputs"
    rep = root / "report"
    T = write_markdown_tables(out)
    md = fill((rep / "report_template.md").read_text(), T)
    (rep / "report.md").write_text(md)
    update_readme(root / "README.md", T["tables"]["results"])
    html = rep / "report.html"
    # pandoc < 2.19 only knows --self-contained; newer versions prefer --embed-resources
    ver = subprocess.run(["pandoc", "--version"], capture_output=True, text=True).stdout.split()[1]
    embed = "--embed-resources" if tuple(map(int, ver.split(".")[:2])) >= (2, 19) else "--self-contained"
    subprocess.run(["pandoc", str(rep / "report.md"), "-o", str(html), "--standalone",
                    embed, "--css", str(rep / "report.css"),
                    "--resource-path", str(rep), "--metadata", "lang=en"], check=True)
    pdf = rep / "report.pdf"
    chrome = find_chrome()
    if chrome is None:
        raise RuntimeError("no PDF engine found (need google-chrome/chromium for HTML->PDF)")
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", html.resolve().as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pages = None
    if shutil.which("pdfinfo"):
        info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
        m = re.search(r"Pages:\s+(\d+)", info)
        pages = int(m.group(1)) if m else None
    print(f"[report] {pdf} ({pages} pages)")
    return pdf
