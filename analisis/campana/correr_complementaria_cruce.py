"""Corridas complementarias al OE4 para el artículo (protocolo fijado el 2026-12-27, antes de simular).

Bloque A. Refinamiento del cruce de 3 dB en Megtron 6: desfase de 16,25 a 19,00 ps cada
    0,25 ps (sin repetir 18 ps), en la forma nominal y en la adversa. 22 corridas.
Bloque B. Comprobación del supuesto de transferencia de la ec. (1): las mismas 40 muestras
    LHS de ancho, Dk, Df y Rz se simulan en ambas formas con el desfase fijo en 17 ps. 80 corridas.
    Se compara Q50-Q5 de la forma adversa con Q50-Q5 de la nominal.
Control. Se repiten dos corridas archivadas (nominal 18 ps y adversa 16 ps); deben coincidir
    en COM con una diferencia <= 0,001 dB. No cuentan como corridas nuevas.

Las 1 071 corridas del registro maestro no se modifican.
"""

from __future__ import annotations

import csv
import json
import sys

import numpy as np

import campana.correr_oe4_regimen_mitigado as oe4
from campana.sobol_sustituto import generar_muestras_lhs
from solver2d import PERFILES_LAMINADO

ORIGEN = oe4.DIR_OE4
DESTINO = oe4.RAIZ_PROY / "datos" / "campana" / "complementaria_cruce"
FORMAS = {"nominal": ("djordjevic_1t", "huray"), "adversa": ("tabulado", "gradiente")}
SKEW_B_PS = 17.0
SEMILLA_B = 20261227


def tareas() -> list[tuple]:
    p = PERFILES_LAMINADO["megtron6"]
    w = json.loads((ORIGEN / "resumen_oe4.json").read_text(encoding="utf-8"))["por_laminado"]["megtron6"]["w_nom_um"]
    malla = [round(float(s), 2) for s in np.arange(16.25, 19.01, 0.25) if abs(s - 18.0) > 1e-9]
    x = oe4._transformar_u_a_fisico_mitigado(
        np.column_stack([generar_muestras_lhs(40, 4, seed=SEMILLA_B), np.zeros(40)]), w, p.rz_min_um, p.rz_max_um)
    filas = []

    def agregar(ident, bloque, idx, v, forma, skew):
        diel, rug = FORMAS[forma]
        filas.append((ident, "megtron6", f"{bloque}_{forma}", idx, *(float(a) for a in v), float(skew), diel, rug,
                      5, 70, 20, str(DESTINO / "s4p" / f"{ident}.s4p")))

    nom = (w, 0.0, 0.0, p.rz_nom_um)
    agregar("CTRL_nominal_18", "control", 0, nom, "nominal", 18.0)
    agregar("CTRL_adversa_16", "control", 0, nom, "adversa", 16.0)
    for forma in FORMAS:
        for k, s in enumerate(malla):
            agregar(f"CA_{forma}_{k:02d}", "cruce", k, nom, forma, s)
        for k, fila in enumerate(x):
            agregar(f"CB_{forma}_{k:02d}", "transferencia", k, fila[:4], forma, SKEW_B_PS)
    return filas


def main() -> None:
    (DESTINO / "s4p").mkdir(parents=True, exist_ok=True)
    oe4.DIR_OE4 = DESTINO                                   # checkpoint propio
    oe4.CACHE_COM = DESTINO / "cache_com.json"              # caché propia
    lista = tareas()
    assert len(lista) == 104
    solo_control = "--control" in sys.argv
    res = oe4._ejecutar_lote_oe4(lista[:2] if solo_control else lista, "complementaria")
    previos = {(r["conjunto"], float(r["skew_ps"])): float(r["COM_dB"])
               for r in csv.DictReader((ORIGEN / "barrido_umbral_oe4.csv").open(encoding="utf-8"))}
    por_id = {r["id_corrida"]: r for r in res}
    for ident, clave in (("CTRL_nominal_18", ("umbral_nom", 18.0)), ("CTRL_adversa_16", ("umbral_peorforma", 16.0))):
        d = por_id[ident]["COM_dB"] - previos[clave]
        print(ident, por_id[ident]["COM_dB"], "diferencia", d)
        assert abs(d) <= 1e-3
    if solo_control:
        return
    with (DESTINO / "corridas_complementarias.csv").open("w", encoding="utf-8", newline="") as fh:
        campos = [k for k in res[0] if k != "s4p_path"]
        w = csv.DictWriter(fh, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(res, key=lambda r: r["id_corrida"]))
    print("listo", len(res))


if __name__ == "__main__":
    main()
