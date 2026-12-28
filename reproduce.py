"""Recompute the reported spreads and draw the article figures from the archived campaign."""
import csv
import json
from collections import Counter
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent / "datos"
OUTPUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("figures")
OUTPUT.mkdir(exist_ok=True, parents=True)
LAMINATES = {"megtron6": "Megtron 6", "fr4": "FR-4"}
PARAMS = ["skew_ps", "rz_um", "w_um", "delta_dk", "rel_df"]
NAMES = ["Intra-pair skew", "Copper roughness", "Trace width", "Permittivity", "Loss tangent"]
TEAL, RED, GRAY = "#006785", "#A04419", "#495763"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#222222", "pdf.fonttype": 42})

def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def summary(k):
    src = BASE / "campana" / f"oe{k}" / f"resumen_oe{k}.json"
    return json.loads(src.read_text(encoding="utf-8"))

def first_crossing(x, y):
    for i in range(len(x) - 1):
        if y[i] >= 3 > y[i + 1]:
            return x[i] + (3 - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
    raise ValueError("No descending 3-dB crossing")

registry = rows(BASE / "registro_de_corridas.csv")
assert len({r["id_corrida"] for r in registry}) == len(registry) == 1071
print("Registered runs", Counter(r["objetivo"] for r in registry))
for k in [3, 4]:
    data = rows(BASE / "campana" / f"oe{k}" / f"muestras_oe{k}.csv")
    for laminate in LAMINATES:
        group = [r for r in data if r["laminado"] == laminate and r["conjunto"] in ("train", "val")]
        for metric, key in [("COM_dB", "sobol_COM"), ("EH_mV", "sobol_EH")]:
            values = np.array([float(r[metric]) for r in group])
            span = np.diff(np.percentile(values, [5, 95])).item()
            reference = summary(k)["por_laminado"][laminate][key]
            assert np.isclose(span, reference["emp_p95_menos_p5"])
            print(k, laminate, metric, "P95-P5", round(span, 4), "n", len(group))
            if metric == "COM_dB":
                print("COM >= 3 dB", (values >= 3).sum(), "/", len(values))

# Total-effect indices from the campaign. Each column describes one material.
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.65), sharey=True)
for ax, (laminate, label) in zip(axes, LAMINATES.items()):
    for k, offset, marker, color, legend in [(3, -.12, "o", TEAL, "0–39 ps"), (4, .12, "s", RED, "0–4 ps")]:
        s = summary(k)["por_laminado"][laminate]["sobol_COM"]
        for i, param in enumerate(PARAMS):
            v = s["st"][param]
            lo, hi = s["st_ic95"][param]
            ax.errorbar(v, i + offset, xerr=[[v-lo], [hi-v]], fmt=marker,
                        ms=4.5, color=color, capsize=2, lw=.9, label=legend if i == 0 else None)
    ax.set_title(label, loc="left", weight="bold", fontsize=9)
    ax.set_xlim(-.035, 1.045)
    ax.set_xticks([0, .25, .50, .75, 1.0])
    ax.set_xlabel("Total-effect index")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=".88", lw=.55)
axes[0].set_yticks(range(len(PARAMS)), NAMES)
axes[0].invert_yaxis()
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
           bbox_to_anchor=(.58, -.01), ncol=2, frameon=False)
fig.subplots_adjust(left=.18, right=.985, bottom=.32, top=.86, wspace=.14)
fig.savefig(OUTPUT / "sensitivity.pdf", bbox_inches="tight", pad_inches=.035)
plt.close(fig)

# Independently reconstruct all four reported threshold crossings.
s = summary(4)["umbral_critico_megtron6"]
scan = rows(BASE / "campana/oe4/barrido_umbral_oe4.csv")
def curve(label):
    points = sorted((float(r["skew_ps"]), float(r["COM_dB"])) for r in scan if r["conjunto"] == label)
    return np.array(points).T
COMP = BASE / "campana" / "complementaria_cruce"
extra = rows(COMP / "corridas_complementarias.csv")
comp = json.loads((COMP / "resumen_complementaria.json").read_text(encoding="utf-8"))
def refined(old, new):
    points = dict(zip(*curve(old)))
    points.update({float(r["skew_ps"]): float(r["COM_dB"]) for r in extra if r["conjunto"] == new})
    return np.array(sorted(points.items())).T
x0, nominal0 = curve("umbral_nom")          # original 2-ps sweep
_, adverse0 = curve("umbral_peorforma")
x, nominal = refined("umbral_nom", "cruce_nominal")
x2, adverse = refined("umbral_peorforma", "cruce_adversa")
assert np.array_equal(x, x2)
assert sum(not r["id_corrida"].startswith("CTRL") for r in extra) == 102

# Transfer factor kappa: ratio of the Q50-Q5 deviations over paired tolerance sets at 17 ps.
def paired(form):
    group = [r for r in extra if r["conjunto"] == f"transferencia_{form}"]
    return np.array([float(r["COM_dB"]) for r in sorted(group, key=lambda r: int(r["idx"]))])
def tail(v, axis=None):
    return np.percentile(v, 50, axis=axis) - np.percentile(v, 5, axis=axis)
pn, pa = paired("nominal"), paired("adversa")
kappa = tail(pa) / tail(pn)
idx = np.random.default_rng(20261227).integers(0, 40, (10000, 40))
klo, khi = np.percentile(tail(pa[idx], 1) / tail(pn[idx], 1), [2.5, 97.5])
assert np.isclose(kappa, comp["transferencia_17ps"]["razon"])
print("kappa", round(kappa, 3), "95% interval", round(klo, 3), round(khi, 3), "below 3 dB", (pn < 3).sum(), (pa < 3).sum())
env = s["envolvente_condicional_oe3"]
grid = np.array(env["skew_fino_ps"])
med, p5 = np.array(env["com_p50_db"]), np.array(env["com_p5_db"])
resolution = summary(1)["por_laminado"]["megtron6"]["resolucion_total_COM_dB"]
archived = np.interp(grid, x0, adverse0) - resolution - (med - p5)
for key, (xs, ys) in {"nom_3db": (x0, nominal0), "peorforma_3db": (x0, adverse0),
                      "p5_tol_3db": (grid, p5), "conservador_total": (grid, archived)}.items():
    threshold = first_crossing(xs, ys)
    assert np.isclose(threshold, s[f"skew_crit_{key}_ps"])
    print("2-ps sweep", key, round(threshold, 4), "ps")
def allowance(k):
    return np.interp(grid, x, adverse) - resolution - k * (med - p5)
print("refined nominal", round(first_crossing(x, nominal), 4), "adverse", round(first_crossing(x, adverse), 4))
for label, k in [("kappa=1", 1), ("estimate", kappa), ("lower", klo), ("upper", khi)]:
    print("combined,", label, round(first_crossing(grid, allowance(k)), 4), "ps")

# Model-form/fabrication ratios with extremes and with a common central 90% span.
low = rows(BASE / "campana/oe4/muestras_oe4.csv")
for laminate in LAMINATES:
    for metric in ["EH_mV", "COM_dB"]:
        form = [float(r[metric]) for r in registry if r["objetivo"] == "OE2" and r["laminado"] == laminate and r["dimension"] == "2D"]
        fab = [float(r[metric]) for r in low if r["laminado"] == laminate and r["conjunto"] in ("train", "val")]
        span = lambda v: np.diff(np.percentile(v, [5, 95])).item()
        print(laminate, metric, "F/P", round(np.ptp(form) / span(fab), 2), "common 90%", round(span(form) / span(fab), 2))

fig, ax = plt.subplots(figsize=(3.48, 2.7))
ax.plot(x, nominal, "o-", ms=3, lw=1.25, color=TEAL, label="Nominal form")
ax.plot(x, adverse, "s--", ms=2.7, lw=1.1, color=GRAY, label="Adverse form")
ax.fill_between(grid, allowance(khi), allowance(klo), color=RED, alpha=.18, lw=0)
ax.plot(grid, allowance(kappa), lw=1.5, color=RED, label="Combined allowance")
ax.axhline(3, color=".25", ls=":", lw=.9)
ax.text(11.8, 2.55, "3 dB", ha="left", va="top", fontsize=7.5)
ax.set(xlim=(11.5,22.5), ylim=(-1.5,8), xlabel="Intra-pair skew (ps)", ylabel="Channel operating margin (dB)")
ax.set_xticks([12,14,16,18,20,22])
ax.legend(frameon=False, loc="lower left", fontsize=7)
ax.grid(axis="y", color=".9", lw=.5)
fig.tight_layout(pad=.4)
fig.savefig(OUTPUT / "threshold.pdf", bbox_inches="tight", pad_inches=.035)
plt.close(fig)
