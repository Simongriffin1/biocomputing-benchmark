"""Fill the article template with numbers from data/processed and copy figures into docs/.

Every number in docs/index.html marked %%NAME%% in the template comes from a results CSV,
so the published article cannot drift from the analysis.

Usage: python scripts/build_site.py
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
DOCS = ROOT / "docs"


def f2(x):
    return f"{x:.2f}"


def ci(lo, hi):
    return f"{lo:.2f} to {hi:.2f}"


def main() -> int:
    rtm = pd.read_csv(P / "robust_rtm.csv").set_index("group")
    hb = pd.read_csv(P / "robust_hboot.csv").set_index("group")
    days = pd.read_csv(P / "robust_days.csv").set_index("measure")
    drift = pd.read_csv(P / "robust_drift_stats.csv").set_index("condition")
    sr = pd.read_csv(P / "silicon_robust_stats.csv").set_index("item").value

    def ratios(p):
        v = [float(sr[k]) for k in sr.index if k.startswith(f"ratio_{p}_chance_")]
        return min(v), max(v)

    qmin, qmax = ratios("qtable")
    rmin, rmax = ratios("reservoir")
    vals = {
        "RTM_HCC": f2(rtm.loc["HCC", "excess_delta"]), "RTM_HCC_CI": ci(rtm.loc["HCC", "ci_lo"], rtm.loc["HCC", "ci_hi"]),
        "RTM_MCC": f2(rtm.loc["MCC", "excess_delta"]), "RTM_MCC_CI": ci(rtm.loc["MCC", "ci_lo"], rtm.loc["MCC", "ci_hi"]),
        "RTM_RST": f2(rtm.loc["RST", "excess_delta"]), "RTM_RST_CI": ci(rtm.loc["RST", "ci_lo"], rtm.loc["RST", "ci_hi"]),
        "CTL_SLOPE": f2(rtm.loc["HCC", "ctl_slope"]),
        "HB_HCC": f2(hb.loc["HCC", "late_minus_ctl"]), "HB_HCC_CI": ci(hb.loc["HCC", "ci_lo"], hb.loc["HCC", "ci_hi"]),
        "HB_MCC": f2(hb.loc["MCC", "late_minus_ctl"]), "HB_MCC_CI": ci(hb.loc["MCC", "ci_lo"], hb.loc["MCC", "ci_hi"]),
        "HB_RST": f2(hb.loc["RST", "late_minus_ctl"]), "HB_RST_CI": ci(hb.loc["RST", "ci_lo"], hb.loc["RST", "ci_hi"]),
        "DAYS_RHO": f2(days.loc["early_hits_vs_day", "median_rho"]),
        "DAYS_POS": str(int(days.loc["early_hits_vs_day", "chips_positive"])),
        "DAYS_P": f2(days.loc["early_hits_vs_day", "wilcoxon_p"]),
        "DRIFT_G0": f"{drift.loc['gameplay', 'first_window']:.1f}", "DRIFT_G3": f"{drift.loc['gameplay', 'last_window']:.1f}",
        "DRIFT_GP": f"{drift.loc['gameplay', 'wilcoxon_p']:.3f}", "DRIFT_GN": str(int(drift.loc["gameplay", "sessions"])),
        "PAD_Q_MIN": f"{qmin:.1f}", "PAD_Q_MAX": f"{qmax:.1f}", "PAD_R_MIN": f"{rmin:.1f}", "PAD_R_MAX": f"{rmax:.1f}",
        "CULT_RATIO": f"{float(sr['culture_ratio_HCC']):.2f}",
        "WORST_SET": sr["worst_qtable_setting"].replace("alpha", "learning rate ").replace("eps", "exploration ").replace("gamma", "discount ").replace("=", ""),
        "WORST_LATE": f"{float(sr['worst_qtable_late']):.2f}",
    }
    html = (DOCS / "index.template.html").read_text()
    for k, v in vals.items():
        html = html.replace(f"%%{k}%%", v)
    left = re.findall(r"%%[A-Z0-9_]+%%", html)
    if left:
        raise SystemExit(f"unfilled placeholders: {sorted(set(left))}")
    (DOCS / "index.html").write_text(html)
    (DOCS / "figures").mkdir(exist_ok=True)
    for f in (ROOT / "figures").glob("*.png"):
        shutil.copy(f, DOCS / "figures" / f.name)
    pdf = ROOT / "writeup" / "griffin-biocomputing-memo.pdf"
    if pdf.exists():
        shutil.copy(pdf, DOCS / pdf.name)
    (DOCS / ".nojekyll").write_text("")
    print("docs/index.html built:", ", ".join(f"{k}={v}" for k, v in vals.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
