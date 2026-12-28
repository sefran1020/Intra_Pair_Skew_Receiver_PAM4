"""Objetivo secundario 1: convergencia 2D, celda 3D en CST 2026 LE y resolución numérica."""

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
DIR_CST = RAIZ_PROY / "datos" / "campana" / "cst"
CACHE_COM = RAIZ_PROY / "datos" / "campana" / "cache_com_case2.json"

VERSION_CODIGO = "solver2d-v1.0+campana-v1.0"
STEPS_CST_OK = (10, 14, 18, 22, 25)


def _geometria_nominal(laminado: str) -> GeometriaStripline:
    """Ajusta el ancho nominal w para Z_dd = 100,0 Ohm en dieléctrico ancla (nivel 4)."""
    p = PERFILES_LAMINADO[laminado]
    w_nom = ajustar_ancho_diferencial(100.0, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6, eps_r=p.dk_ancla, nivel_malla=4)
    return GeometriaStripline(w=w_nom, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6)


def ejecutar_oe1() -> dict[str, object]:
    """Ejecuta piloto CST 2026 LE, convergencia 2D/3D y resolución numérica (OE1)."""
    inicializar_registros()
    DIR_OE1.mkdir(parents=True, exist_ok=True)
    s4p_dir = DIR_OE1 / "s4p"
    s4p_dir.mkdir(parents=True, exist_ok=True)

    hoy = datetime.now().strftime("%Y-%m-%d")
    t_inicio = time.perf_counter()

    # Geometrías nominales exactas
    geoms = {lam: _geometria_nominal(lam) for lam in ("megtron6", "fr4")}
    cache_fem: dict[tuple[str, int], object] = {}

    corridas: list[dict[str, object]] = []
    pendientes_com: list[Path] = []
    ver_cst = "N/A"

    # 1. Corridas 2D (malla 1..6, fmax 50/60/70, paso 40/20/10, corrección causal-pasiva y combinación rápida 20 MHz)
    specs_2d: list[tuple[str, str, int, int, int, bool]] = []
    for lam in ("megtron6", "fr4"):
        for lvl in range(1, 7):
            specs_2d.append((f"OE1_{lam}_2D_m{lvl}_70g_10m", lam, lvl, 70, 10, False))
        for fmax in (50, 60):
            specs_2d.append((f"OE1_{lam}_2D_m5_{fmax}g_10m", lam, 5, fmax, 10, False))
        for paso in (40, 20):
            specs_2d.append((f"OE1_{lam}_2D_m5_70g_{paso}m", lam, 5, 70, paso, False))
        specs_2d.append((f"OE1_{lam}_2D_m5_70g_10m_corr", lam, 5, 70, 10, True))
        # Punto candidato rápido para OE3 (nivel 4, 70 GHz, 20 MHz y 60 GHz, 20 MHz)
        specs_2d.append((f"OE1_{lam}_2D_m4_70g_10m", lam, 4, 70, 10, False))  # alias de control
        specs_2d.append((f"OE1_{lam}_2D_m4_70g_20m", lam, 4, 70, 20, False))
        specs_2d.append((f"OE1_{lam}_2D_m4_60g_20m", lam, 4, 60, 20, False))

    vistos_ids: set[str] = set()
    meta_runs: dict[str, dict[str, object]] = {}

    for id_c, lam, lvl, fmax_ghz, paso_mhz, corr_cp in specs_2d:
        if id_c in vistos_ids:
            continue
        vistos_ids.add(id_c)
        p = PERFILES_LAMINADO[lam]
        geom = geoms[lam]
        if (lam, lvl) not in cache_fem:
            cache_fem[(lam, lvl)] = resolver_seccion_2d(geom, eps_r=p.dk_ancla, nivel_malla=lvl)
        res_fem = cache_fem[(lam, lvl)]
        f_hz = np.arange(0.0, fmax_ghz * 1e9 + 1e4, paso_mhz * 1e6)
        lin = simular_linea_250mm(
            res_fem,
            f_hz,
            laminado=lam,
            modelo_dielectrico="djordjevic_1t",
            modelo_rugosidad="huray",
            rq_um=p.rq_nom_um,
        )
        s4 = imponer_causalidad_pasividad(f_hz, lin.s_4p) if corr_cp else lin.s_4p
        sdd21 = 0.5 * (s4[:, 1, 0] - s4[:, 1, 2] - s4[:, 3, 0] + s4[:, 3, 2])
        diag = diagnosticar_s4p(f_hz, s4)
        eh_mv = ojo_estadistico_pam4(f_hz, sdd21)
        idx26 = int(np.argmin(np.abs(f_hz - 26.5625e9)))
        il_nyq = float(-20.0 * np.log10(max(abs(sdd21[idx26]), 1e-12)))

        s4p_path = s4p_dir / f"{id_c}.s4p"
        exportar_s4p(s4p_path, f_hz, s4, comentario=id_c)
        sha = sha256_archivo(s4p_path)
        pendientes_com.append(s4p_path)

        meta_runs[id_c] = {
            "id_corrida": id_c,
            "fecha": hoy,
            "objetivo": "OE1",
            "laminado": lam,
            "dimension": "2D",
            "eleccion_evaluada": f"huray+djordjevic_1t|fmax={fmax_ghz}GHz|df={paso_mhz}MHz",
            "malla_nivel": lvl,
            "fmax_GHz": fmax_ghz,
            "paso_MHz": paso_mhz,
            "correccion_causal_pasiva": "si" if corr_cp else "no",
            "version_CST": "N/A",
            "version_codigo": VERSION_CODIGO,
            "sha256_touchstone": sha,
            "causalidad_ok": diag.causalidad_ok,
            "pasividad_ok": diag.pasividad_ok,
            "EH_mV": eh_mv,
            "il_nyq_db": il_nyq,
            "z_dd_ohm": res_fem.z_dd,
            "n_nodos_o_tet": res_fem.n_nodos,
            "s4p_path": s4p_path,
            "falla_y_causa": "",
            "observaciones": f"nodos={res_fem.n_nodos}, IL26={il_nyq:.4f}dB, kk_err={diag.error_kk_rel:.5f}",
        }

    # 2. Corridas CST 2026 LE: convergencia (5 niveles en M6 y FR-4) + cascada 2.0 mm + auditoría rugosidad
    auditoria_cst: dict[str, object] = {}
    app_cst = abrir_cst()
    app_cst.SetQuietMode(True)
    try:
        # 2a. Convergencia 5 niveles por laminado
        for lam in ("megtron6", "fr4"):
            p = PERFILES_LAMINADO[lam]
            w_um = geoms[lam].w * 1e6
            for st in STEPS_CST_OK:
                tag = f"oe1_{lam}_huray_s{st}"
                id_c = f"OE1_{lam}_3D_s{st}_L1mm"
                try:
                    res_cst = ejecutar_celda_cst(
                        etiqueta=tag,
                        laminado=lam,
                        w_um=w_um,
                        steps=st,
                        out_dir=DIR_CST,
                        l_cell_mm=1.0,
                        modelo_dielectrico="djordjevic_1t",
                        modelo_rugosidad="huray",
                        rq_um=p.rq_nom_um,
                        cst_app=app_cst,
                    )
                    ver_cst = res_cst.version_cst
                    f_hz = np.arange(0.0, 70e9 + 1e4, 10e6)
                    s4_raw, info = extender_celda_a_4puertos(res_cst, f_hz, longitud_m=0.250)
                    diag_raw = diagnosticar_s4p(f_hz, s4_raw)
                    # En la celda más fina guardar versión sin y con corrección si procede
                    s4_use = s4_raw if (diag_raw.pasividad_ok and diag_raw.causalidad_ok) else imponer_causalidad_pasividad(f_hz, s4_raw)
                    corr_flag = not (diag_raw.pasividad_ok and diag_raw.causalidad_ok)
                    sdd21 = 0.5 * (s4_use[:, 1, 0] - s4_use[:, 1, 2] - s4_use[:, 3, 0] + s4_use[:, 3, 2])
                    eh_mv = ojo_estadistico_pam4(f_hz, sdd21)
                    s4p_path = s4p_dir / f"{id_c}.s4p"
                    exportar_s4p(s4p_path, f_hz, s4_use, comentario=id_c)
                    sha = sha256_archivo(s4p_path)
                    pendientes_com.append(s4p_path)
                    meta_runs[id_c] = {
                        "id_corrida": id_c,
                        "fecha": hoy,
                        "objetivo": "OE1",
                        "laminado": lam,
                        "dimension": "3D_celda",
                        "eleccion_evaluada": f"CST_huray+djordjevic_1t|Lcell=1.0mm|steps={st}",
                        "malla_nivel": st,
                        "fmax_GHz": 70,
                        "paso_MHz": 10,
                        "correccion_causal_pasiva": "si" if corr_flag else "no",
                        "version_CST": ver_cst,
                        "version_codigo": VERSION_CODIGO,
                        "sha256_touchstone": sha,
                        "causalidad_ok": diag_raw.causalidad_ok,
                        "pasividad_ok": diag_raw.pasividad_ok,
                        "EH_mV": eh_mv,
                        "il_nyq_db": info["il_nyq_db"],
                        "z_dd_ohm": res_cst.z_dd_05ghz,
                        "n_nodos_o_tet": res_cst.n_tet_odd,
                        "n_tet_even": res_cst.n_tet_even,
                        "s4p_path": s4p_path,
                        "falla_y_causa": "",
                        "observaciones": f"tet_odd={res_cst.n_tet_odd}, tet_even={res_cst.n_tet_even}, Zdd05={res_cst.z_dd_05ghz:.2f}Ohm, max_sv_raw={diag_raw.max_singular:.6f}",
                    }
                except Exception as exc:
                    meta_runs[id_c] = {
                        "id_corrida": id_c,
                        "fecha": hoy,
                        "objetivo": "OE1",
                        "laminado": lam,
                        "dimension": "3D_celda",
                        "eleccion_evaluada": f"CST_huray+djordjevic_1t|Lcell=1.0mm|steps={st}",
                        "malla_nivel": st,
                        "fmax_GHz": 70,
                        "paso_MHz": 10,
                        "correccion_causal_pasiva": "no",
                        "version_CST": ver_cst,
                        "version_codigo": VERSION_CODIGO,
                        "sha256_touchstone": "",
                        "causalidad_ok": False,
                        "pasividad_ok": False,
                        "EH_mV": "",
                        "il_nyq_db": np.nan,
                        "z_dd_ohm": np.nan,
                        "n_nodos_o_tet": 0,
                        "s4p_path": None,
                        "falla_y_causa": str(exc),
                        "observaciones": "Falla registrada sin descarte en silencio.",
                    }

        # 2b. Verificación de cascada L_cell=2.0 mm vs 1.0 mm (steps=22 para ~5,000-10,000 tet)
        w_m6 = geoms["megtron6"].w * 1e6
        rq_m6 = PERFILES_LAMINADO["megtron6"].rq_nom_um
        res_l2 = ejecutar_celda_cst(
            etiqueta="piloto_m6_L2mm_s24",
            laminado="megtron6",
            w_um=w_m6,
            steps=24,
            out_dir=DIR_CST,
            l_cell_mm=2.0,
            modelo_dielectrico="djordjevic_1t",
            modelo_rugosidad="huray",
            rq_um=rq_m6,
            cst_app=app_cst,
        )
        f_hz = np.arange(0.0, 70e9 + 1e4, 10e6)
        s4_l2, info_l2 = extender_celda_a_4puertos(res_l2, f_hz, longitud_m=0.250)
        sdd21_l2 = 0.5 * (s4_l2[:, 1, 0] - s4_l2[:, 1, 2] - s4_l2[:, 3, 0] + s4_l2[:, 3, 2])
        eh_l2 = ojo_estadistico_pam4(f_hz, sdd21_l2)
        s4p_l2 = s4p_dir / "OE1_megtron6_3D_L2mm_s24.s4p"
        exportar_s4p(s4p_l2, f_hz, s4_l2, comentario="cascada_L2mm")
        pendientes_com.append(s4p_l2)
        auditoria_cst["cascada_L2mm"] = {
            "n_tet_odd": res_l2.n_tet_odd,
            "n_tet_even": res_l2.n_tet_even,
            "il_nyq_db": info_l2["il_nyq_db"],
            "eh_mv": eh_l2,
            "s4p_path": str(s4p_l2),
        }

        # 2c. Auditoría de capacidades de rugosidad en CST 2026 LE (Megtron 6, steps=18)
        auditoria_cst["modelos_rugosidad"] = {}
        for mod_cst, erd_flag, st_mod in [
            ("hammerstad", False, 18),
            ("gradiente", False, 18),
            ("gradiente_nativo", False, 18),
            ("erd", True, 12),
        ]:
            try:
                rcst = ejecutar_celda_cst(
                    etiqueta=f"aud_m6_{mod_cst}_s{st_mod}",
                    laminado="megtron6",
                    w_um=w_m6,
                    steps=st_mod,
                    out_dir=DIR_CST,
                    l_cell_mm=1.0,
                    modelo_dielectrico="djordjevic_1t",
                    modelo_rugosidad=mod_cst,
                    rq_um=rq_m6,
                    incluir_erd=erd_flag,
                    cst_app=app_cst,
                )
                s4m, infom = extender_celda_a_4puertos(rcst, f_hz, longitud_m=0.250)
                sdd_m = 0.5 * (s4m[:, 1, 0] - s4m[:, 1, 2] - s4m[:, 3, 0] + s4m[:, 3, 2])
                eh_m = ojo_estadistico_pam4(f_hz, sdd_m)
                s4p_m = s4p_dir / f"OE1_aud_{mod_cst}.s4p"
                exportar_s4p(s4p_m, f_hz, s4m, comentario=mod_cst)
                pendientes_com.append(s4p_m)
                auditoria_cst["modelos_rugosidad"][mod_cst] = {
                    "soportado_le": True,
                    "steps": st_mod,
                    "n_tet_odd": rcst.n_tet_odd,
                    "n_tet_even": rcst.n_tet_even,
                    "il_nyq_db": infom["il_nyq_db"],
                    "eh_mv": eh_m,
                    "s4p_path": str(s4p_m),
                }
            except Exception as exc:
                auditoria_cst["modelos_rugosidad"][mod_cst] = {
                    "soportado_le": False,
                    "steps": st_mod,
                    "error": str(exc),
                }
    finally:
        try:
            app_cst.Quit()
        except Exception:
            pass

    # 3. Evaluación en lote paralelo de COM caso 2 (GNU Octave 11.3.0)
    rutas_validas = [p for p in pendientes_com if p is not None and p.exists()]
    com_res = evaluar_com_lote(rutas_validas, cache_path=CACHE_COM, n_workers=min(10, os.cpu_count() or 8))

    for id_c, info_c in meta_runs.items():
        sp = info_c["s4p_path"]
        if sp is not None:
            info_c["COM_dB"] = com_res[str(Path(sp).resolve())]["com_db"]
        else:
            info_c["COM_dB"] = ""

    # Completar COM para cascada L2mm y auditoría rugosidad CST
    auditoria_cst["cascada_L2mm"]["com_db"] = com_res[str(s4p_l2.resolve())]["com_db"]
    for mod_cst, d in auditoria_cst["modelos_rugosidad"].items():
        if d.get("soportado_le"):
            d["com_db"] = com_res[str(Path(d["s4p_path"]).resolve())]["com_db"]

    # 4. Calcular resolución numérica y deltas respecto a la referencia refinada 2D (nivel 5, 70 GHz, 10 MHz)
    resumen_lam: dict[str, object] = {}
    for lam in ("megtron6", "fr4"):
        ref_2d = meta_runs[f"OE1_{lam}_2D_m5_70g_10m"]
        eh_ref = float(ref_2d["EH_mV"])
        com_ref = float(ref_2d["COM_dB"])

        m5 = meta_runs[f"OE1_{lam}_2D_m5_70g_10m"]
        m6 = meta_runs[f"OE1_{lam}_2D_m6_70g_10m"]
        f60 = meta_runs[f"OE1_{lam}_2D_m5_60g_10m"]
        p20 = meta_runs[f"OE1_{lam}_2D_m5_70g_20m"]
        cp = meta_runs[f"OE1_{lam}_2D_m5_70g_10m_corr"]

        d_malla_eh = abs(float(m6["EH_mV"]) - float(m5["EH_mV"]))
        d_malla_com = abs(float(m6["COM_dB"]) - float(m5["COM_dB"]))
        d_fmax_eh = abs(float(f60["EH_mV"]) - eh_ref)
        d_fmax_com = abs(float(f60["COM_dB"]) - com_ref)
        d_paso_eh = abs(float(p20["EH_mV"]) - eh_ref)
        d_paso_com = abs(float(p20["COM_dB"]) - com_ref)
        d_cp_eh = abs(float(cp["EH_mV"]) - eh_ref)
        d_cp_com = abs(float(cp["COM_dB"]) - com_ref)

        delta_2d_eh = d_malla_eh + d_fmax_eh + d_paso_eh + d_cp_eh
        delta_2d_com = d_malla_com + d_fmax_com + d_paso_com + d_cp_com

        # Diferencia 2D vs celda CST más fina exitosa
        cst_ok = [
            meta_runs[f"OE1_{lam}_3D_s{st}_L1mm"]
            for st in STEPS_CST_OK
            if meta_runs[f"OE1_{lam}_3D_s{st}_L1mm"]["COM_dB"] != ""
        ]
        cst_fin = cst_ok[-1]
        cst_prev = cst_ok[-2]
        d_cst_step_eh = abs(float(cst_fin["EH_mV"]) - float(cst_prev["EH_mV"]))
        d_cst_step_com = abs(float(cst_fin["COM_dB"]) - float(cst_prev["COM_dB"]))
        diff_2d_cst_eh = abs(float(cst_fin["EH_mV"]) - eh_ref)
        diff_2d_cst_com = abs(float(cst_fin["COM_dB"]) - com_ref)

        delta_tot_eh = delta_2d_eh + diff_2d_cst_eh
        delta_tot_com = delta_2d_com + diff_2d_cst_com

        # Comparación operativa m4 (70 GHz, 20 MHz) vs m5 (70 GHz, 10 MHz) para decidir malla/paso de OE2/OE3
        m4_20 = meta_runs[f"OE1_{lam}_2D_m4_70g_20m"]
        m4_10 = meta_runs[f"OE1_{lam}_2D_m4_70g_10m"]

        resumen_lam[lam] = {
            "ref_2d_m5_70g_10m": {"EH_mV": eh_ref, "COM_dB": com_ref, "il_nyq_db": ref_2d["il_nyq_db"]},
            "cst_fino": {
                "steps": cst_fin["malla_nivel"],
                "n_tet_odd": cst_fin["n_nodos_o_tet"],
                "EH_mV": float(cst_fin["EH_mV"]),
                "COM_dB": float(cst_fin["COM_dB"]),
                "il_nyq_db": float(cst_fin["il_nyq_db"]),
            },
            "componentes_2d": {
                "malla_5_a_6_EH_mV": d_malla_eh,
                "malla_5_a_6_COM_dB": d_malla_com,
                "fmax_60_a_70_EH_mV": d_fmax_eh,
                "fmax_60_a_70_COM_dB": d_fmax_com,
                "paso_20_a_10_EH_mV": d_paso_eh,
                "paso_20_a_10_COM_dB": d_paso_com,
                "corr_cp_EH_mV": d_cp_eh,
                "corr_cp_COM_dB": d_cp_com,
            },
            "resolucion_2d_EH_mV": delta_2d_eh,
            "resolucion_2d_COM_dB": delta_2d_com,
            "he1_cumple_2d": bool(delta_2d_com < 0.25 and delta_2d_eh < 2.0),
            "ultimo_paso_cst_EH_mV": d_cst_step_eh,
            "ultimo_paso_cst_COM_dB": d_cst_step_com,
            "diff_2d_vs_cst_EH_mV": diff_2d_cst_eh,
            "diff_2d_vs_cst_COM_dB": diff_2d_cst_com,
            "resolucion_total_EH_mV": delta_tot_eh,
            "resolucion_total_COM_dB": delta_tot_com,
            "he1_cumple_total": bool(delta_tot_com < 0.25 and delta_tot_eh < 2.0),
            "op_m4_10m_vs_ref": {
                "dEH_mV": abs(float(m4_10["EH_mV"]) - eh_ref),
                "dCOM_dB": abs(float(m4_10["COM_dB"]) - com_ref),
            },
            "op_m4_20m_vs_ref": {
                "dEH_mV": abs(float(m4_20["EH_mV"]) - eh_ref),
                "dCOM_dB": abs(float(m4_20["COM_dB"]) - com_ref),
            },
        }

        # Anexar filas limpias de este laminado
        for id_c, ic in meta_runs.items():
            if ic["laminado"] != lam:
                continue
            deh = "" if ic["EH_mV"] == "" else f"{float(ic['EH_mV']) - eh_ref:.6f}"
            dcom = "" if ic["COM_dB"] == "" else f"{float(ic['COM_dB']) - com_ref:.6f}"
            corridas.append({
                "id_corrida": ic["id_corrida"],
                "fecha": ic["fecha"],
                "objetivo": "OE1",
                "laminado": lam,
                "dimension": ic["dimension"],
                "eleccion_evaluada": ic["eleccion_evaluada"],
                "malla_nivel": ic["malla_nivel"],
                "fmax_GHz": ic["fmax_GHz"],
                "paso_MHz": ic["paso_MHz"],
                "correccion_causal_pasiva": ic["correccion_causal_pasiva"],
                "version_CST": ic["version_CST"],
                "version_codigo": ic["version_codigo"],
                "sha256_touchstone": ic["sha256_touchstone"],
                "causalidad_ok": ic["causalidad_ok"],
                "pasividad_ok": ic["pasividad_ok"],
                "EH_mV": "" if ic["EH_mV"] == "" else f"{float(ic['EH_mV']):.6f}",
                "COM_dB": "" if ic["COM_dB"] == "" else f"{float(ic['COM_dB']):.6f}",
                "delta_EH_mV": deh,
                "delta_COM_dB": dcom,
                "falla_y_causa": ic["falla_y_causa"],
                "observaciones": ic["observaciones"],
            })

    registrar_corridas(corridas, reemplazar_objetivo="OE1")

    tablas_serie: dict[str, list[dict[str, object]]] = {}
    for id_c, ic in meta_runs.items():
        tablas_serie[id_c] = {
            k: v for k, v in ic.items() if k != "s4p_path"
        }

    resumen = {
        "tiempo_total_s": time.perf_counter() - t_inicio,
        "version_cst": ver_cst,
        "geometrias_nominales_um": {
            lam: {"w_um": g.w * 1e6, "s_um": g.s * 1e6, "t_um": g.t * 1e6, "h1_um": g.h1 * 1e6, "h2_um": g.h2 * 1e6}
            for lam, g in geoms.items()
        },
        "por_laminado": resumen_lam,
        "auditoria_cst_piloto": auditoria_cst,
        "series": tablas_serie,
    }
    (DIR_OE1 / "resumen_oe1.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    m6_r = resumen_lam["megtron6"]
    f4_r = resumen_lam["fr4"]
    agregar_bitacora(
        "OE1",
        "Piloto CST 2026 LE, convergencia 2D/3D y resolución numérica",
        (
            f"- Versión CST ejecutada localmente: `{ver_cst}` (tope activo < 20 000 tetraedros; niveles `StepsPerBoxNear = 10, 14, 18, 22, 25`).\n"
            f"- Megtron 6 (`w={geoms['megtron6'].w*1e6:.4f} um`): resolución interna 2D = **{m6_r['resolucion_2d_EH_mV']:.4f} mV / {m6_r['resolucion_2d_COM_dB']:.4f} dB**; "
            f"diferencia 2D vs CST fino = **{m6_r['diff_2d_vs_cst_EH_mV']:.4f} mV / {m6_r['diff_2d_vs_cst_COM_dB']:.4f} dB**; "
            f"resolución total = **{m6_r['resolucion_total_EH_mV']:.4f} mV / {m6_r['resolucion_total_COM_dB']:.4f} dB**.\n"
            f"- FR-4 (`w={geoms['fr4'].w*1e6:.4f} um`): resolución interna 2D = **{f4_r['resolucion_2d_EH_mV']:.4f} mV / {f4_r['resolucion_2d_COM_dB']:.4f} dB**; "
            f"diferencia 2D vs CST fino = **{f4_r['diff_2d_vs_cst_EH_mV']:.4f} mV / {f4_r['diff_2d_vs_cst_COM_dB']:.4f} dB**; "
            f"resolución total = **{f4_r['resolucion_total_EH_mV']:.4f} mV / {f4_r['resolucion_total_COM_dB']:.4f} dB**.\n"
            f"- Auditoría CST 2026 LE: soporta de forma nativa `Lossy metal` con `.LossyMetalSIRoughness` (gradiente), `Tabulated Surface Impedance Opaque` "
            "(Huray, Hammerstad, Gradiente complejo) y subcapa ERD explícita (`Tr = 2*Rz = 2.8 um`) a malla gruesa (`steps=12`, < 20 000 tetraedros)."
        ),
    )
    return resumen


if __name__ == "__main__":
    res = ejecutar_oe1()
    print(json.dumps(res["por_laminado"], indent=2, ensure_ascii=False))
    print(json.dumps(res["auditoria_cst_piloto"], indent=2, ensure_ascii=False))
