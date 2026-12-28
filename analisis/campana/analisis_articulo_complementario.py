"""Análisis complementarios del artículo sobre salidas archivadas (sin simulaciones nuevas).

1. Razón forma/fabricación con el mismo estadístico en ambos lados.
2. Validación cruzada del sustituto de COM en Megtron 6 (0-4 ps) y del orden de factores.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import warnings

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

RAIZ = Path(__file__).resolve().parents[2]
CAMP = RAIZ / "datos" / "campana"
DESTINO = CAMP / "complementaria_cruce"
P = ["w_um", "delta_dk", "rel_df", "rz_um", "skew_ps"]


def filas(ruta):
    with ruta.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def p90(v):
    a, b = np.percentile(v, [5, 95])
    return float(b - a)


def main():
    reg = filas(RAIZ / "datos" / "registro_de_corridas.csv")
    mit = [r for r in filas(CAMP / "oe4" / "muestras_oe4.csv") if r["conjunto"] in ("train", "val")]
    rng = np.random.default_rng(20261227)
    out = {"razones": {}, "validacion_cruzada_com_m6": {}}
    for lam in ("megtron6", "fr4"):
        for m in ("EH_mV", "COM_dB"):
            forma = np.array([float(r[m]) for r in reg if r["objetivo"] == "OE2" and r["laminado"] == lam and r["dimension"] == "2D"])
            fab = np.array([float(r[m]) for r in mit if r["laminado"] == lam])
            assert len(forma) == 12
            idx = rng.integers(0, len(fab), (4000, len(fab)))
            q = np.percentile(fab[idx], [5, 95], axis=1)
            lo, hi = np.percentile(q[1] - q[0], [2.5, 97.5])
            out["razones"][f"{lam}_{m}"] = {
                "maxmin_sobre_p90": float(np.ptp(forma) / p90(fab)),
                "p90_forma": p90(forma), "p90_fab": p90(fab), "p90_fab_ic95": [float(lo), float(hi)],
                "p90_sobre_p90": p90(forma) / p90(fab),
                "sd_sobre_sd": float(forma.std(ddof=1) / fab.std(ddof=1)),
            }
    d = [r for r in mit if r["laminado"] == "megtron6"]
    X = np.array([[float(r[p]) for p in P] for r in d])
    y = np.array([float(r["COM_dB"]) for r in d])
    pasos = lambda: make_pipeline(StandardScaler(), PolynomialFeatures(3, include_bias=False), RidgeCV(np.logspace(-6, 3, 25)))
    q2, rm = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(20):
            yp = cross_val_predict(pasos(), X, y, cv=KFold(10, shuffle=True, random_state=s))
            q2.append(1 - ((y - yp) ** 2).sum() / ((y - y.mean()) ** 2).sum())
            rm.append(float(np.sqrt(((y - yp) ** 2).mean())))
        # Orden de factores por permutación sobre predicciones fuera de muestra
        gana = 0
        for s in range(200):
            i = rng.integers(0, len(y), len(y))
            Z = (X[i] - X[i].mean(0)) / X[i].std(0)
            b, *_ = np.linalg.lstsq(np.c_[np.ones(len(i)), Z], y[i], rcond=None)
            gana += int(np.argmax(b[1:] ** 2) == 0)
    Z = (X - X.mean(0)) / X.std(0)
    b, *_ = np.linalg.lstsq(np.c_[np.ones(len(y)), Z], y, rcond=None)
    fit = np.c_[np.ones(len(y)), Z] @ b
    out["validacion_cruzada_com_m6"] = {
        "n": len(y), "q2_10fold_media": float(np.mean(q2)), "q2_10fold_min": float(min(q2)), "q2_10fold_max": float(max(q2)),
        "rmse_media_db": float(np.mean(rm)),
        "src2_lineal": dict(zip(P, (b[1:] ** 2 / y.var()).tolist())),
        "r2_lineal": float(1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        "bootstrap_ancho_primero": gana / 200,
    }
    DESTINO.mkdir(exist_ok=True, parents=True)
    (DESTINO / "analisis_archivados.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
