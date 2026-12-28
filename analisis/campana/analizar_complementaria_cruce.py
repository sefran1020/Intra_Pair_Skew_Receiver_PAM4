"""Analiza las 102 corridas complementarias (escrito antes de disponer de los resultados).

Regla del bloque B: la transferencia de la ec. (1) se considera adecuada si la razón
(Q50-Q5 adversa)/(Q50-Q5 nominal) a 17 ps tiene un IC 95 % por remuestreo pareado que incluye 1.
Si la cola adversa es mayor, se informa además el cruce recalculado con esa razón.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

CAMP = Path(__file__).resolve().parents[2] / "datos" / "campana"
DIR = CAMP / "complementaria_cruce"


def filas(p):
    with p.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def cruce(x, y, u=3.0):
    for i in range(len(x) - 1):
        if y[i] >= u > y[i + 1]:
            return float(x[i] + (u - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    return None


def main():
    s4 = json.loads((CAMP / "oe4" / "resumen_oe4.json").read_text(encoding="utf-8"))["umbral_critico_megtron6"]
    s1 = json.loads((CAMP / "oe1" / "resumen_oe1.json").read_text(encoding="utf-8"))["por_laminado"]["megtron6"]
    nuevas = filas(DIR / "corridas_complementarias.csv")
    prev = filas(CAMP / "oe4" / "barrido_umbral_oe4.csv")

    def curva(viejo, nuevo):
        p = {float(r["skew_ps"]): float(r["COM_dB"]) for r in prev if r["conjunto"] == viejo}
        p |= {float(r["skew_ps"]): float(r["COM_dB"]) for r in nuevas if r["conjunto"] == nuevo}
        x = np.array(sorted(p))
        return x, np.array([p[a] for a in x])

    xn, yn = curva("umbral_nom", "cruce_nominal")
    xa, ya = curva("umbral_peorforma", "cruce_adversa")
    env = s4["envolvente_condicional_oe3"]
    g = np.array(env["skew_fino_ps"]); med = np.array(env["com_p50_db"]); p5 = np.array(env["com_p5_db"])
    r, ult = s1["resolucion_total_COM_dB"], s1["ultimo_paso_cst_COM_dB"]
    ad = np.interp(g, xa, ya)
    out = {"n_nuevas": sum(not x["id_corrida"].startswith("CTRL") for x in nuevas),
           "cruce_nominal": cruce(xn, yn), "cruce_adversa": cruce(xa, ya),
           "cruce_combinado": cruce(g, ad - r - (med - p5)),
           "cruce_combinado_con_ultimo_cambio_3d": cruce(g, ad - r - ult - (med - p5)),
           "previos": {k: s4[f"skew_crit_{k}_3db_ps"] for k in ("nom", "peorforma")} | {"combinado": s4["skew_crit_conservador_total_ps"]},
           "malla": {"skew": xn.tolist(), "nominal": yn.tolist(), "adversa": ya.tolist()}}
    B = {f: np.array([float(x["COM_dB"]) for x in sorted((x for x in nuevas if x["conjunto"] == f"transferencia_{f}"), key=lambda x: int(x["idx"]))])
         for f in ("nominal", "adversa")}
    cola = lambda v: np.percentile(v, 50) - np.percentile(v, 5)
    rng = np.random.default_rng(20261227)
    i = rng.integers(0, 40, (10000, 40))
    cb = {f: np.percentile(B[f][i], 50, axis=1) - np.percentile(B[f][i], 5, axis=1) for f in B}
    ic = np.percentile(cb["adversa"] / cb["nominal"], [2.5, 97.5])
    raz = cola(B["adversa"]) / cola(B["nominal"])
    out["transferencia_17ps"] = {
        "n": 40, "cola_nominal_db": cola(B["nominal"]), "cola_adversa_db": cola(B["adversa"]), "razon": raz, "razon_ic95": ic.tolist(),
        "incluye_1": bool(ic[0] <= 1 <= ic[1]), "cola_sustituto_17ps_db": float(np.interp(17, g, med - p5)),
        "sd_nominal": float(B["nominal"].std(ddof=1)), "sd_adversa": float(B["adversa"].std(ddof=1)),
        "p5_adversa": float(np.percentile(B["adversa"], 5)), "p5_nominal": float(np.percentile(B["nominal"], 5)),
        "bajo_3db": {f: int((B[f] < 3).sum()) for f in B},
        "correlacion": float(np.corrcoef(B["nominal"], B["adversa"])[0, 1]),
        "cruce_combinado_cola_escalada": cruce(g, ad - r - max(raz, 1) * (med - p5)),
        "cruce_combinado_cola_ic_sup": cruce(g, ad - r - max(ic[1], 1) * (med - p5))}
    (DIR / "resumen_complementaria.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
