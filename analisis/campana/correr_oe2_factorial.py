"""Objetivo secundario 2: diseño factorial completo 4x3x2 y ANOVA de efectos."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import time
import numpy as np

from entorno import abrir_cst

from campana.causalidad_pasividad import diagnosticar_s4p, imponer_causalidad_pasividad
from campana.com_batch import evaluar_com_lote, sha256_archivo
from campana.cst_celda_stripline import ejecutar_celda_cst, extender_celda_a_4puertos
from campana.registro_utils import agregar_bitacora, inicializar_registros, registrar_corridas
from solver2d import (
    GeometriaStripline,
    PERFILES_LAMINADO,
    exportar_s4p,
    ojo_estadistico_pam4,
    resolver_seccion_2d,
    simular_linea_250mm,
)
from solver2d.fem2d import ajustar_ancho_diferencial

RAIZ_PROY = Path(__file__).resolve().parents[2]
DIR_OE1 = RAIZ_PROY / "datos" / "campana" / "oe1"
DIR_OE2 = RAIZ_PROY / "datos" / "campana" / "oe2"
DIR_CST = RAIZ_PROY / "datos" / "campana" / "cst"
CACHE_COM = RAIZ_PROY / "datos" / "campana" / "cache_com_case2.json"

VERSION_CODIGO = "solver2d-v1.0+campana-v1.0"
RUGOSIDADES = ("hammerstad", "huray", "gradiente", "erd")
DIELECTRICOS = ("djordjevic_1t", "djordjevic_2t", "tabulado")
LAMINADOS = ("megtron6", "fr4")


def _clasificar_efecto(
    abs_eh_mv: float,
    abs_com_db: float,
    res_eh_mv: float,
    res_com_db: float,
    cruza_3db: bool = False,
) -> str:
    """Clasifica un efecto o desviación según escala de relevancia y resolución numérica."""
    if abs_com_db <= res_com_db and abs_eh_mv <= res_eh_mv and not cruza_3db:
        return "no_resuelta"
    if abs_com_db > 1.0 or abs_eh_mv > 8.0 or cruza_3db:
        return "decisiva"
    if abs_com_db >= 0.25 or abs_eh_mv >= 2.0:
        return "moderada"
    return "despreciable"


def ejecutar_oe2() -> dict[str, object]:
    """Ejecuta el factorial 4x3x2 en solver2d más cruces en CST 2026 LE y calcula ANOVA."""
    inicializar_registros()
    DIR_OE2.mkdir(parents=True, exist_ok=True)
    s4p_dir = DIR_OE2 / "s4p"
    s4p_dir.mkdir(parents=True, exist_ok=True)

    hoy = datetime.now().strftime("%Y-%m-%d")
    t0 = time.perf_counter()

    res_oe1 = json.loads((DIR_OE1 / "resumen_oe1.json").read_text(encoding="utf-8"))
    nivel_malla = 5
    fmax_ghz = 70
    paso_mhz = 10
    f_hz = np.arange(0.0, fmax_ghz * 1e9 + 1e4, paso_mhz * 1e6)

    geoms: dict[str, GeometriaStripline] = {}
    fems: dict[str, object] = {}
    for lam in LAMINADOS:
        p = PERFILES_LAMINADO[lam]
        w_nom = ajustar_ancho_diferencial(100.0, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6, eps_r=p.dk_ancla, nivel_malla=4)
        geoms[lam] = GeometriaStripline(w=w_nom, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6)
        fems[lam] = resolver_seccion_2d(geoms[lam], eps_r=p.dk_ancla, nivel_malla=nivel_malla)

    pendientes_com: list[Path] = []
    celdas_2d: dict[str, dict[str, object]] = {}

    # 1. Factorial completo 2D (24 configuraciones)
    for lam in LAMINADOS:
        p = PERFILES_LAMINADO[lam]
        fem = fems[lam]
        for diel in DIELECTRICOS:
            for rug in RUGOSIDADES:
                id_c = f"OE2_{lam}_2D_{diel}_{rug}"
                lin = simular_linea_250mm(
                    fem,
                    f_hz,
                    laminado=lam,
                    modelo_dielectrico=diel,
                    modelo_rugosidad=rug,
                    rq_um=p.rq_nom_um,
                )
                diag = diagnosticar_s4p(f_hz, lin.s_4p)
                s4 = lin.s_4p
                corr = False
                if not (diag.pasividad_ok and diag.causalidad_ok):
                    s4 = imponer_causalidad_pasividad(f_hz, s4)
                    corr = True
                sdd21 = 0.5 * (s4[:, 1, 0] - s4[:, 1, 2] - s4[:, 3, 0] + s4[:, 3, 2])
                eh_mv = ojo_estadistico_pam4(f_hz, sdd21)
                idx26 = int(np.argmin(np.abs(f_hz - 26.5625e9)))
                il_nyq = float(-20.0 * np.log10(max(abs(sdd21[idx26]), 1e-12)))

                s4p_path = s4p_dir / f"{id_c}.s4p"
                exportar_s4p(s4p_path, f_hz, s4, comentario=id_c)
                sha = sha256_archivo(s4p_path)
                pendientes_com.append(s4p_path)

                celdas_2d[id_c] = {
                    "id_corrida": id_c,
                    "laminado": lam,
                    "dielectrico": diel,
                    "rugosidad": rug,
                    "dimension": "2D",
                    "correccion_causal_pasiva": "si" if corr else "no",
                    "version_CST": "N/A",
                    "sha256_touchstone": sha,
                    "causalidad_ok": diag.causalidad_ok,
                    "pasividad_ok": diag.pasividad_ok,
                    "EH_mV": eh_mv,
                    "il_nyq_db": il_nyq,
                    "s4p_path": s4p_path,
                    "observaciones": f"IL26={il_nyq:.4f}dB, kk_err={diag.error_kk_rel:.5f}",
                }

    # 2. Cruces de verificación en CST 2026 LE (modelos soportados, steps=18)
    cruces_cst: dict[str, dict[str, object]] = {}
    specs_cst = [
        ("megtron6", "djordjevic_1t", "huray", "oe1_megtron6_huray_s18"),
        ("megtron6", "djordjevic_1t", "hammerstad", "aud_m6_hammerstad_s18"),
        ("megtron6", "djordjevic_1t", "gradiente", "aud_m6_gradiente_s18"),
        ("megtron6", "djordjevic_1t", "gradiente_nativo", "aud_m6_gradiente_nativo_s18"),
        ("megtron6", "tabulado", "huray", "oe2_m6_tabulado_huray_s18"),
        ("fr4", "djordjevic_1t", "huray", "oe1_fr4_huray_s18"),
        ("fr4", "djordjevic_1t", "hammerstad", "oe2_fr4_hammerstad_s18"),
        ("fr4", "djordjevic_1t", "gradiente", "oe2_fr4_gradiente_s18"),
        ("fr4", "tabulado", "huray", "oe2_fr4_tabulado_huray_s18"),
    ]
    app_cst = abrir_cst()
    app_cst.SetQuietMode(True)
    ver_cst = "N/A"
    try:
        for lam, diel, rug, tag in specs_cst:
            p = PERFILES_LAMINADO[lam]
            w_um = geoms[lam].w * 1e6
            id_c = f"OE2_{lam}_3D_{diel}_{rug}"
            try:
                rcst = ejecutar_celda_cst(
                    etiqueta=tag,
                    laminado=lam,
                    w_um=w_um,
                    steps=18,
                    out_dir=DIR_CST,
                    l_cell_mm=1.0,
                    modelo_dielectrico=diel,
                    modelo_rugosidad=rug,
                    rq_um=p.rq_nom_um,
                    cst_app=app_cst,
                )
                ver_cst = rcst.version_cst
                s4_raw, info = extender_celda_a_4puertos(rcst, f_hz, longitud_m=0.250)
                diag = diagnosticar_s4p(f_hz, s4_raw)
                s4 = s4_raw if (diag.pasividad_ok and diag.causalidad_ok) else imponer_causalidad_pasividad(f_hz, s4_raw)
                corr = not (diag.pasividad_ok and diag.causalidad_ok)
                sdd21 = 0.5 * (s4[:, 1, 0] - s4[:, 1, 2] - s4[:, 3, 0] + s4[:, 3, 2])
                eh_mv = ojo_estadistico_pam4(f_hz, sdd21)
                s4p_path = s4p_dir / f"{id_c}.s4p"
                exportar_s4p(s4p_path, f_hz, s4, comentario=id_c)
                sha = sha256_archivo(s4p_path)
                pendientes_com.append(s4p_path)
                cruces_cst[id_c] = {
                    "id_corrida": id_c,
                    "laminado": lam,
                    "dielectrico": diel,
                    "rugosidad": rug,
                    "dimension": "3D_celda",
                    "correccion_causal_pasiva": "si" if corr else "no",
                    "version_CST": ver_cst,
                    "sha256_touchstone": sha,
                    "causalidad_ok": diag.causalidad_ok,
                    "pasividad_ok": diag.pasividad_ok,
                    "EH_mV": eh_mv,
                    "il_nyq_db": info["il_nyq_db"],
                    "s4p_path": s4p_path,
                    "observaciones": f"tet_odd={rcst.n_tet_odd}, IL26={info['il_nyq_db']:.4f}dB",
                }
            except Exception as exc:
                cruces_cst[id_c] = {
                    "id_corrida": id_c,
                    "laminado": lam,
                    "dielectrico": diel,
                    "rugosidad": rug,
                    "dimension": "3D_celda",
                    "error": str(exc),
                    "s4p_path": None,
                }
    finally:
        try:
            app_cst.Quit()
        except Exception:
            pass

    # 3. Evaluar COM caso 2 en lote paralelo
    com_res = evaluar_com_lote(pendientes_com, cache_path=CACHE_COM, n_workers=min(14, os.cpu_count() or 12))
    for d in list(celdas_2d.values()) + list(cruces_cst.values()):
        sp = d.get("s4p_path")
        if sp is not None:
            d["COM_dB"] = com_res[str(Path(sp).resolve())]["com_db"]

    # 4. ANOVA 4x3 fija por laminado y contraste contra resolución numérica
    anova_por_lam: dict[str, object] = {}
    corridas_csv: list[dict[str, object]] = []

    for lam in LAMINADOS:
        # Usamos resolución 2D para contrastar efectos puramente 2D y también reportamos vs total (con CST)
        r_lam = res_oe1["por_laminado"][lam]
        res_2d_eh = float(r_lam["resolucion_2d_EH_mV"])
        res_2d_com = float(r_lam["resolucion_2d_COM_dB"])
        res_tot_eh = float(r_lam["resolucion_total_EH_mV"])
        res_tot_com = float(r_lam["resolucion_total_COM_dB"])

        ref = celdas_2d[f"OE2_{lam}_2D_djordjevic_1t_huray"]
        eh_ref = float(ref["EH_mV"])
        com_ref = float(ref["COM_dB"])

        mat_eh = np.zeros((len(RUGOSIDADES), len(DIELECTRICOS)), dtype=float)
        mat_com = np.zeros((len(RUGOSIDADES), len(DIELECTRICOS)), dtype=float)
        for i, rug in enumerate(RUGOSIDADES):
            for j, diel in enumerate(DIELECTRICOS):
                c = celdas_2d[f"OE2_{lam}_2D_{diel}_{rug}"]
                mat_eh[i, j] = float(c["EH_mV"])
                mat_com[i, j] = float(c["COM_dB"])

        def _stats_anova(mat: np.ndarray, res_2d: float, res_tot: float, ref_val: float, es_com: bool) -> dict[str, object]:
            grand = float(np.mean(mat))
            m_r = np.mean(mat, axis=1)
            m_d = np.mean(mat, axis=0)
            eff_r = {RUGOSIDADES[i]: float(m_r[i] - grand) for i in range(len(RUGOSIDADES))}
            eff_d = {DIELECTRICOS[j]: float(m_d[j] - grand) for j in range(len(DIELECTRICOS))}
            inter = mat - m_r[:, None] - m_d[None, :] + grand
            ss_tot = float(np.sum((mat - grand) ** 2))
            ss_r = float(len(DIELECTRICOS) * np.sum((m_r - grand) ** 2))
            ss_d = float(len(RUGOSIDADES) * np.sum((m_d - grand) ** 2))
            ss_rd = float(np.sum(inter**2))

            span_r = float(np.max(m_r) - np.min(m_r))
            span_d = float(np.max(m_d) - np.min(m_d))
            span_global = float(np.max(mat) - np.min(mat))
            max_inter_abs = float(np.max(np.abs(inter)))
            span_inter_amplitud = float(np.max(inter) - np.min(inter))

            pares = {
                "hammerstad_menos_huray": float(m_r[0] - m_r[1]),
                "hammerstad_menos_gradiente": float(m_r[0] - m_r[2]),
                "hammerstad_menos_erd": float(m_r[0] - m_r[3]),
                "huray_menos_gradiente": float(m_r[1] - m_r[2]),
                "huray_menos_erd": float(m_r[1] - m_r[3]),
            }
            cruza_3db = bool(es_com and (np.min(mat) < 3.0 <= np.max(mat)))
            return {
                "media_global": grand,
                "min": float(np.min(mat)),
                "max": float(np.max(mat)),
                "span_global": span_global,
                "medias_rugosidad": {RUGOSIDADES[i]: float(m_r[i]) for i in range(len(RUGOSIDADES))},
                "medias_dielectrico": {DIELECTRICOS[j]: float(m_d[j]) for j in range(len(DIELECTRICOS))},
                "efectos_principales_rugosidad": eff_r,
                "efectos_principales_dielectrico": eff_d,
                "rango_principal_rugosidad": span_r,
                "rango_principal_dielectrico": span_d,
                "interaccion_matriz": {
                    f"{DIELECTRICOS[j]}__{RUGOSIDADES[i]}": float(inter[i, j])
                    for i in range(len(RUGOSIDADES))
                    for j in range(len(DIELECTRICOS))
                },
                "max_abs_interaccion": max_inter_abs,
                "amplitud_interaccion": span_inter_amplitud,
                "ss_total": ss_tot,
                "ss_rugosidad": ss_r,
                "ss_dielectrico": ss_d,
                "ss_interaccion": ss_rd,
                "pct_var_rugosidad": 100.0 * ss_r / max(ss_tot, 1e-30),
                "pct_var_dielectrico": 100.0 * ss_d / max(ss_tot, 1e-30),
                "pct_var_interaccion": 100.0 * ss_rd / max(ss_tot, 1e-30),
                "contrastes_rugosidad": pares,
                "cruza_umbral_3db": cruza_3db,
                "ref_nominal": ref_val,
                "res_2d": res_2d,
                "res_tot": res_tot,
            }

        ae = _stats_anova(mat_eh, res_2d_eh, res_tot_eh, eh_ref, False)
        ac = _stats_anova(mat_com, res_2d_com, res_tot_com, com_ref, True)

        rel_2d = {
            "global": _clasificar_efecto(ae["span_global"], ac["span_global"], res_2d_eh, res_2d_com, ac["cruza_umbral_3db"]),
            "rugosidad": _clasificar_efecto(ae["rango_principal_rugosidad"], ac["rango_principal_rugosidad"], res_2d_eh, res_2d_com, False),
            "dielectrico": _clasificar_efecto(ae["rango_principal_dielectrico"], ac["rango_principal_dielectrico"], res_2d_eh, res_2d_com, False),
            "interaccion": _clasificar_efecto(ae["max_abs_interaccion"], ac["max_abs_interaccion"], res_2d_eh, res_2d_com, False),
        }
        rel_tot = {
            "global": _clasificar_efecto(ae["span_global"], ac["span_global"], res_tot_eh, res_tot_com, ac["cruza_umbral_3db"]),
            "rugosidad": _clasificar_efecto(ae["rango_principal_rugosidad"], ac["rango_principal_rugosidad"], res_tot_eh, res_tot_com, False),
            "dielectrico": _clasificar_efecto(ae["rango_principal_dielectrico"], ac["rango_principal_dielectrico"], res_tot_eh, res_tot_com, False),
            "interaccion": _clasificar_efecto(ae["max_abs_interaccion"], ac["max_abs_interaccion"], res_tot_eh, res_tot_com, False),
        }

        # Tabla por celda con delta vs referencia nominal del laminado
        celdas_lam = {}
        for diel in DIELECTRICOS:
            for rug in RUGOSIDADES:
                c = celdas_2d[f"OE2_{lam}_2D_{diel}_{rug}"]
                deh = float(c["EH_mV"]) - eh_ref
                dcom = float(c["COM_dB"]) - com_ref
                celdas_lam[f"{diel}__{rug}"] = {
                    "EH_mV": float(c["EH_mV"]),
                    "COM_dB": float(c["COM_dB"]),
                    "delta_EH_mV": deh,
                    "delta_COM_dB": dcom,
                    "il_nyq_db": float(c["il_nyq_db"]),
                    "relevancia_vs_2d": _clasificar_efecto(abs(deh), abs(dcom), res_2d_eh, res_2d_com, (com_ref >= 3.0) != (float(c["COM_dB"]) >= 3.0)),
                    "relevancia_vs_tot": _clasificar_efecto(abs(deh), abs(dcom), res_tot_eh, res_tot_com, (com_ref >= 3.0) != (float(c["COM_dB"]) >= 3.0)),
                }

        anova_por_lam[lam] = {
            "EH_mV": ae,
            "COM_dB": ac,
            "relevancia_vs_res2d": rel_2d,
            "relevancia_vs_restot": rel_tot,
            "celdas": celdas_lam,
        }

        for d in [v for v in list(celdas_2d.values()) + list(cruces_cst.values()) if v["laminado"] == lam]:
            if d.get("s4p_path") is None:
                continue
            corridas_csv.append({
                "id_corrida": d["id_corrida"],
                "fecha": hoy,
                "objetivo": "OE2",
                "laminado": lam,
                "dimension": d["dimension"],
                "eleccion_evaluada": f"{d['rugosidad']}+{d['dielectrico']}",
                "malla_nivel": nivel_malla if d["dimension"] == "2D" else 18,
                "fmax_GHz": fmax_ghz,
                "paso_MHz": paso_mhz,
                "correccion_causal_pasiva": d["correccion_causal_pasiva"],
                "version_CST": d["version_CST"],
                "version_codigo": VERSION_CODIGO,
                "sha256_touchstone": d["sha256_touchstone"],
                "causalidad_ok": d["causalidad_ok"],
                "pasividad_ok": d["pasividad_ok"],
                "EH_mV": f"{float(d['EH_mV']):.6f}",
                "COM_dB": f"{float(d['COM_dB']):.6f}",
                "delta_EH_mV": f"{float(d['EH_mV']) - eh_ref:.6f}",
                "delta_COM_dB": f"{float(d['COM_dB']) - com_ref:.6f}",
                "falla_y_causa": "",
                "observaciones": d["observaciones"],
            })

    registrar_corridas(corridas_csv, reemplazar_objetivo="OE2")

    # Evaluación formal de HE2
    max_span_supera_res = any(
        (anova_por_lam[l]["COM_dB"]["span_global"] > anova_por_lam[l]["COM_dB"]["res_tot"])
        or (anova_por_lam[l]["EH_mV"]["span_global"] > anova_por_lam[l]["EH_mV"]["res_tot"])
        for l in LAMINADOS
    )
    inter_moderada = any(
        anova_por_lam[l]["relevancia_vs_res2d"]["interaccion"] in ("moderada", "decisiva")
        for l in LAMINADOS
    )
    he2_aceptada = bool(max_span_supera_res and inter_moderada)

    cruces_resumen = {
        k: {kk: vv for kk, vv in d.items() if kk != "s4p_path"}
        for k, d in cruces_cst.items()
    }

    resumen = {
        "tiempo_total_s": time.perf_counter() - t0,
        "config_2d": {"nivel_malla": nivel_malla, "fmax_GHz": fmax_ghz, "paso_MHz": paso_mhz},
        "anova_por_laminado": anova_por_lam,
        "cruces_cst_3d": cruces_resumen,
        "he2": {
            "diferencia_extremos_supera_resolucion": max_span_supera_res,
            "interaccion_alcanza_moderada": inter_moderada,
            "he2_aceptada": he2_aceptada,
        },
    }
    (DIR_OE2 / "resumen_oe2.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    m6a = anova_por_lam["megtron6"]
    f4a = anova_por_lam["fr4"]
    agregar_bitacora(
        "OE2",
        "Factorial completo 4x3x2 y ANOVA de forma",
        (
            f"- 24 configuraciones 2D evaluadas a `nivel=5, fmax=70 GHz, df=10 MHz` + {len(cruces_resumen)} cruces CST 3D (`steps=18`).\n"
            f"- Megtron 6: rango global = **{m6a['EH_mV']['span_global']:.3f} mV / {m6a['COM_dB']['span_global']:.4f} dB** "
            f"(rugosidad `{m6a['relevancia_vs_res2d']['rugosidad']}`, dieléctrico `{m6a['relevancia_vs_res2d']['dielectrico']}`, interacción `{m6a['relevancia_vs_res2d']['interaccion']}`).\n"
            f"- FR-4: rango global = **{f4a['EH_mV']['span_global']:.3f} mV / {f4a['COM_dB']['span_global']:.4f} dB** "
            f"(rugosidad `{f4a['relevancia_vs_res2d']['rugosidad']}`, dieléctrico `{f4a['relevancia_vs_res2d']['dielectrico']}`, interacción `{f4a['relevancia_vs_res2d']['interaccion']}`).\n"
            f"- Veredicto **HE2**: **{'ACEPTADA' if he2_aceptada else 'RECHAZADA (se conserva H0)'}**."
        ),
    )
    return resumen


if __name__ == "__main__":
    r = ejecutar_oe2()
    print("HE2:", json.dumps(r["he2"], indent=2))
    for lam in LAMINADOS:
        print(lam, "rel_2d:", r["anova_por_laminado"][lam]["relevancia_vs_res2d"])
        print(lam, "COM span:", r["anova_por_laminado"][lam]["COM_dB"]["span_global"], "inter_max:", r["anova_por_laminado"][lam]["COM_dB"]["max_abs_interaccion"])
        print(lam, "EH span:", r["anova_por_laminado"][lam]["EH_mV"]["span_global"], "inter_max:", r["anova_por_laminado"][lam]["EH_mV"]["max_abs_interaccion"])
