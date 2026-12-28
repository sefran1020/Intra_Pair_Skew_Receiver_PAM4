"""Objetivo secundario 3: muestreo LHS, modelos sustitutos (Q^2 >= 0.90) e índices de Sobol."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import ctypes
from datetime import datetime
import json
import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

from pathlib import Path
import time
import numpy as np
from scipy.stats import norm

from campana.causalidad_pasividad import diagnosticar_s4p, imponer_causalidad_pasividad
from campana.com_batch import evaluar_com_lote, sha256_archivo
from campana.registro_utils import agregar_bitacora, inicializar_registros, registrar_corridas
from campana.sobol_sustituto import (
    ajustar_mejor_sustituto,
    estimar_sobol_saltelli,
    generar_muestras_lhs,
)
from solver2d import (
    GeometriaStripline,
    PERFILES_LAMINADO,
    exportar_s4p,
    ojo_estadistico_pam4,
    resolver_seccion_2d,
    simular_linea_250mm,
)
from solver2d.fem2d import ajustar_ancho_diferencial
from solver2d.materiales import rz_a_rq_triangular

RAIZ_PROY = Path(__file__).resolve().parents[2]
DIR_OE1 = RAIZ_PROY / "datos" / "campana" / "oe1"
DIR_OE2 = RAIZ_PROY / "datos" / "campana" / "oe2"
DIR_OE3 = RAIZ_PROY / "datos" / "campana" / "oe3"
CACHE_COM = RAIZ_PROY / "datos" / "campana" / "cache_com_case2.json"

VERSION_CODIGO = "solver2d-v1.0+campana-v1.0"
NOMBRES_VARS = ("w_um", "delta_dk", "rel_df", "rz_um", "skew_ps")
SEEDS_LAM = {
    "megtron6": {"train": 20261202, "val": 20261212},
    "fr4": {"train": 20261203, "val": 20261213},
}


def _transformar_u_a_fisico(u: np.ndarray, w_nom_um: float, rz_min_um: float, rz_max_um: float) -> np.ndarray:
    """Transforma U[0,1]^5 a variables físicas (w_um ~ N(w_nom, 11 um), U uniforme en las 4 restantes)."""
    u_arr = np.asarray(u, dtype=float)
    x = np.empty_like(u_arr)
    u0 = np.clip(u_arr[:, 0], 1e-6, 1.0 - 1e-6)
    x[:, 0] = norm.ppf(u0, loc=w_nom_um, scale=11.0)
    x[:, 1] = -0.22 + 0.44 * u_arr[:, 1]
    x[:, 2] = -0.10 + 0.20 * u_arr[:, 2]
    x[:, 3] = rz_min_um + (rz_max_um - rz_min_um) * u_arr[:, 3]
    x[:, 4] = 0.0 + 39.0 * u_arr[:, 4]
    return x


def _evaluar_una_muestra_2d(tarea: tuple) -> dict[str, object]:
    """Worker aislado: resuelve FEM 2D, propaga 250 mm, exporta .s4p y calcula EH PAM-4."""
    (
        id_c,
        lam,
        conjunto,
        idx_muestra,
        w_um,
        delta_dk,
        rel_df,
        rz_um,
        skew_ps,
        nivel_malla,
        fmax_ghz,
        paso_mhz,
        s4p_path_str,
    ) = tarea
    p = PERFILES_LAMINADO[lam]
    dk_eff = p.dk_ancla + delta_dk
    geom = GeometriaStripline(w=w_um * 1e-6, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6)
    fem = resolver_seccion_2d(geom, eps_r=dk_eff, nivel_malla=nivel_malla)
    f_hz = np.arange(0.0, fmax_ghz * 1e9 + 1e4, paso_mhz * 1e6)
    lin = simular_linea_250mm(
        fem,
        f_hz,
        laminado=lam,
        modelo_dielectrico="djordjevic_1t",
        modelo_rugosidad="huray",
        rq_um=rz_a_rq_triangular(rz_um),
        longitud_m=0.250,
        skew_s=skew_ps * 1e-12,
        delta_dk=delta_dk,
        rel_df=rel_df,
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

    s4p_path = Path(s4p_path_str)
    exportar_s4p(s4p_path, f_hz, s4, comentario=id_c)
    sha = sha256_archivo(s4p_path)
    return {
        "id_corrida": id_c,
        "laminado": lam,
        "conjunto": conjunto,
        "idx": idx_muestra,
        "w_um": w_um,
        "delta_dk": delta_dk,
        "rel_df": rel_df,
        "rz_um": rz_um,
        "skew_ps": skew_ps,
        "correccion_causal_pasiva": "si" if corr else "no",
        "sha256_touchstone": sha,
        "causalidad_ok": diag.causalidad_ok,
        "pasividad_ok": diag.pasividad_ok,
        "EH_mV": eh_mv,
        "il_nyq_db": il_nyq,
        "z_dd_ohm": fem.z_dd,
        "s4p_path": s4p_path_str,
    }


def _init_worker_baja_prioridad() -> None:
    """Ajusta la prioridad del worker a BELOW_NORMAL para reducir carga térmica."""
    try:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def _guardar_json_atomico(ruta: Path, datos: object) -> None:
    """Escribe JSON de forma atómica usando archivo temporal + os.replace."""
    tmp = ruta.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, ruta)


def _simular_tanda(
    lam: str,
    conjunto: str,
    u_pts: np.ndarray,
    w_nom_um: float,
    nivel_malla: int,
    fmax_ghz: int,
    paso_mhz: int,
    s4p_dir: Path,
    offset_idx: int = 0,
) -> list[dict[str, object]]:
    """Simula un bloque de muestras LHS en paralelo y evalúa COM por bloques con checkpoint."""
    p = PERFILES_LAMINADO[lam]
    x_phys = _transformar_u_a_fisico(u_pts, w_nom_um, p.rz_min_um, p.rz_max_um)

    tareas = []
    for k, row in enumerate(x_phys):
        idx_m = offset_idx + k
        id_c = f"OE3_{lam}_{conjunto}_{idx_m:03d}"
        s4p_p = s4p_dir / f"{id_c}.s4p"
        tareas.append((
            id_c,
            lam,
            conjunto,
            idx_m,
            float(row[0]),
            float(row[1]),
            float(row[2]),
            float(row[3]),
            float(row[4]),
            nivel_malla,
            fmax_ghz,
            paso_mhz,
            str(s4p_p),
        ))

    ckpt_path = DIR_OE3 / "checkpoint_2d_oe3.json"
    if ckpt_path.exists():
        checkpoint_2d: dict[str, dict[str, object]] = json.loads(ckpt_path.read_text(encoding="utf-8"))
    else:
        checkpoint_2d = {}

    resultados: list[dict[str, object]] = []
    pendientes_2d: list[tuple] = []
    for t in tareas:
        id_c = str(t[0])
        prev = checkpoint_2d.get(id_c)
        if prev is not None:
            s4p_prev = Path(str(prev.get("s4p_path", "")))
            if s4p_prev.exists() and s4p_prev.stat().st_size > 1_000_000:
                resultados.append(prev)
                continue
        pendientes_2d.append(t)

    if pendientes_2d:
        n_cpu_2d = 5
        total_tandas = len(tareas)
        with ProcessPoolExecutor(max_workers=n_cpu_2d, initializer=_init_worker_baja_prioridad) as pool:
            for ini in range(0, len(pendientes_2d), 25):
                sub = pendientes_2d[ini : ini + 25]
                futs = [pool.submit(_evaluar_una_muestra_2d, t) for t in sub]
                for fut in as_completed(futs):
                    res_item = fut.result()
                    resultados.append(res_item)
                    checkpoint_2d[str(res_item["id_corrida"])] = res_item
                _guardar_json_atomico(ckpt_path, checkpoint_2d)
                print(f"[OE3 2D] {lam} {conjunto}: {len(resultados)}/{total_tandas}", flush=True)
                if ini + 25 < len(pendientes_2d):
                    time.sleep(5.0)
        time.sleep(10.0)
    else:
        print(f"[OE3 2D] {lam} {conjunto}: {len(resultados)}/{len(tareas)} (desde checkpoint)", flush=True)

    resultados.sort(key=lambda d: int(d["idx"]))

    # Evaluar COM caso 2 en lotes de 25 con 5 workers y pausa térmica de 10 s
    rutas = [Path(d["s4p_path"]) for d in resultados]
    com_map: dict[str, dict[str, float]] = {}
    n_wrk = 5
    hubo_octave = False
    for ini in range(0, len(rutas), 25):
        lote = rutas[ini : ini + 25]
        t_b0 = time.perf_counter()
        res_lote = evaluar_com_lote(lote, cache_path=CACHE_COM, n_workers=n_wrk)
        dt_b = time.perf_counter() - t_b0
        com_map.update(res_lote)
        print(
            f"[OE3 COM] {lam} {conjunto}: {min(ini + 25, len(rutas))}/{len(rutas)} (lote {dt_b:.1f}s)",
            flush=True,
        )
        if dt_b > 2.0:
            hubo_octave = True
            if ini + 25 < len(rutas):
                time.sleep(10.0)
    if hubo_octave:
        time.sleep(10.0)

    for d in resultados:
        d["COM_dB"] = float(com_map[str(Path(d["s4p_path"]).resolve())]["com_db"])
    return resultados


def ejecutar_oe3(nivel_malla: int = 5, fmax_ghz: int = 70, paso_mhz: int = 20) -> dict[str, object]:
    """Ejecuta LHS (200+50 por laminado), verifica Q^2 >= 0.90, estima Sobol y contrasta HE3/HG."""
    inicializar_registros()
    DIR_OE3.mkdir(parents=True, exist_ok=True)
    s4p_dir = DIR_OE3 / "s4p"
    s4p_dir.mkdir(parents=True, exist_ok=True)

    hoy = datetime.now().strftime("%Y-%m-%d")
    t0 = time.perf_counter()

    res_oe1 = json.loads((DIR_OE1 / "resumen_oe1.json").read_text(encoding="utf-8"))
    res_oe2 = json.loads((DIR_OE2 / "resumen_oe2.json").read_text(encoding="utf-8"))

    # Validar con OE1 que paso_20_a_10 en nivel 5 esté dentro de < 0.025 dB y < 0.2 mV
    if nivel_malla == 5 and fmax_ghz == 70 and paso_mhz == 20:
        for lam in ("megtron6", "fr4"):
            chk = res_oe1["por_laminado"][lam]["componentes_2d"]
            if chk["paso_20_a_10_COM_dB"] > 0.025 or chk["paso_20_a_10_EH_mV"] > 0.20:
                paso_mhz = 10
                break

    resumen_lam: dict[str, object] = {}
    todas_filas_muestras: list[dict[str, object]] = []
    corridas_csv: list[dict[str, object]] = []

    for lam in ("megtron6", "fr4"):
        p = PERFILES_LAMINADO[lam]
        w_nom_um = ajustar_ancho_diferencial(100.0, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6, eps_r=p.dk_ancla, nivel_malla=4) * 1e6

        ref_nom = res_oe1["por_laminado"][lam]["ref_2d_m5_70g_10m"]
        eh_ref = float(ref_nom["EH_mV"])
        com_ref = float(ref_nom["COM_dB"])
        res_tot_eh = float(res_oe1["por_laminado"][lam]["resolucion_total_EH_mV"])
        res_tot_com = float(res_oe1["por_laminado"][lam]["resolucion_total_COM_dB"])

        u_tr = generar_muestras_lhs(200, 5, seed=SEEDS_LAM[lam]["train"])
        u_val = generar_muestras_lhs(50, 5, seed=SEEDS_LAM[lam]["val"])

        sims_tr = _simular_tanda(lam, "train", u_tr, w_nom_um, nivel_malla, fmax_ghz, paso_mhz, s4p_dir, offset_idx=0)
        sims_val = _simular_tanda(lam, "val", u_val, w_nom_um, nivel_malla, fmax_ghz, paso_mhz, s4p_dir, offset_idx=0)

        def _xy(sims: list[dict[str, object]]):
            x = np.array([[d["w_um"], d["delta_dk"], d["rel_df"], d["rz_um"], d["skew_ps"]] for d in sims], dtype=float)
            eh = np.array([float(d["EH_mV"]) for d in sims], dtype=float)
            com = np.array([float(d["COM_dB"]) for d in sims], dtype=float)
            return x, eh, com

        x_tr, eh_tr, com_tr = _xy(sims_tr)
        x_val, eh_val, com_val = _xy(sims_val)

        # Ajustar sustitutos; añadir tandas de 100 si Q^2 < 0.90 (máx 2 tandas extra)
        tanda = 0
        while tanda <= 2:
            m_eh, nom_eh, q2_eh, rmse_eh = ajustar_mejor_sustituto(x_tr, eh_tr, x_val, eh_val, seed=SEEDS_LAM[lam]["train"])
            m_com, nom_com, q2_com, rmse_com = ajustar_mejor_sustituto(x_tr, com_tr, x_val, com_val, seed=SEEDS_LAM[lam]["train"] + 50)
            if q2_eh >= 0.90 and q2_com >= 0.90:
                break
            tanda += 1
            if tanda > 2:
                raise RuntimeError(f"Q^2 < 0.90 tras 400 muestras en {lam}: EH={q2_eh:.4f}, COM={q2_com:.4f}")
            u_ext = generar_muestras_lhs(100, 5, seed=20261220 + (0 if lam == "megtron6" else 10) + tanda)
            sims_ext = _simular_tanda(lam, "train", u_ext, w_nom_um, nivel_malla, fmax_ghz, paso_mhz, s4p_dir, offset_idx=len(sims_tr))
            sims_tr.extend(sims_ext)
            x_tr, eh_tr, com_tr = _xy(sims_tr)

        def _fn_fisico(u_sob: np.ndarray, wn: float = w_nom_um, rmin: float = p.rz_min_um, rmax: float = p.rz_max_um) -> np.ndarray:
            return _transformar_u_a_fisico(u_sob, wn, rmin, rmax)

        sob_eh = estimar_sobol_saltelli(
            modelo=m_eh,
            transformar_fn=_fn_fisico,
            nombres_variables=NOMBRES_VARS,
            nombre_metrica="EH_mV",
            modelo_nombre=nom_eh,
            q2_val=q2_eh,
            rmse_val=rmse_eh,
            n_train=len(sims_tr),
            n_val=len(sims_val),
            n_base=32768,
            n_boot=500,
            seed=SEEDS_LAM[lam]["train"],
        )
        sob_com = estimar_sobol_saltelli(
            modelo=m_com,
            transformar_fn=_fn_fisico,
            nombres_variables=NOMBRES_VARS,
            nombre_metrica="COM_dB",
            modelo_nombre=nom_com,
            q2_val=q2_com,
            rmse_val=rmse_com,
            n_train=len(sims_tr),
            n_val=len(sims_val),
            n_base=32768,
            n_boot=500,
            seed=SEEDS_LAM[lam]["train"] + 77,
        )

        # Dispersión empírica directa sobre todas las muestras simuladas
        all_sims = sims_tr + sims_val
        eh_emp = np.array([float(d["EH_mV"]) for d in all_sims], dtype=float)
        com_emp = np.array([float(d["COM_dB"]) for d in all_sims], dtype=float)
        emp_p5_eh, emp_p50_eh, emp_p95_eh = (float(v) for v in np.percentile(eh_emp, [5, 50, 95]))
        emp_p5_com, emp_p50_com, emp_p95_com = (float(v) for v in np.percentile(com_emp, [5, 50, 95]))

        # Verificar HE3: ST(skew) + ST(delta_dk) > 0.50 sin solapamiento de IC 95% con los otros 3 parámetros
        def _test_he3(sob) -> dict[str, object]:
            st_dom = float(sob.st["skew_ps"] + sob.st["delta_dk"])
            lo_dom = min(sob.st_ic95["skew_ps"][0], sob.st_ic95["delta_dk"][0])
            hi_otros = max(sob.st_ic95[v][1] for v in ("w_um", "rel_df", "rz_um"))
            sin_solape = bool(lo_dom > hi_otros)
            return {
                "suma_st_skew_y_dk": st_dom,
                "min_ic95_inf_skew_dk": float(lo_dom),
                "max_ic95_sup_otros": float(hi_otros),
                "sin_solapamiento_ic95": sin_solape,
                "cumple_he3": bool(st_dom > 0.50 and sin_solape),
            }

        disp_eh = float(sob_eh.mc_p95 - sob_eh.mc_p5)
        disp_com = float(sob_com.mc_p95 - sob_com.mc_p5)
        cruza_3db_oe3 = bool(np.min(com_emp) < 3.0 <= np.max(com_emp))

        resumen_lam[lam] = {
            "w_nom_um": w_nom_um,
            "n_train": len(sims_tr),
            "n_val": len(sims_val),
            "sobol_EH": {
                "modelo": sob_eh.modelo_elegido,
                "q2_val": sob_eh.q2_validacion,
                "rmse_val": sob_eh.rmse_validacion,
                "s1": sob_eh.s1,
                "s1_ic95": {k: list(v) for k, v in sob_eh.s1_ic95.items()},
                "st": sob_eh.st,
                "st_ic95": {k: list(v) for k, v in sob_eh.st_ic95.items()},
                "mc_p5": sob_eh.mc_p5,
                "mc_p50": sob_eh.mc_p50,
                "mc_p95": sob_eh.mc_p95,
                "mc_p95_menos_p5": disp_eh,
                "emp_p5": emp_p5_eh,
                "emp_p50": emp_p50_eh,
                "emp_p95": emp_p95_eh,
                "emp_p95_menos_p5": emp_p95_eh - emp_p5_eh,
                "he3": _test_he3(sob_eh),
            },
            "sobol_COM": {
                "modelo": sob_com.modelo_elegido,
                "q2_val": sob_com.q2_validacion,
                "rmse_val": sob_com.rmse_validacion,
                "s1": sob_com.s1,
                "s1_ic95": {k: list(v) for k, v in sob_com.s1_ic95.items()},
                "st": sob_com.st,
                "st_ic95": {k: list(v) for k, v in sob_com.st_ic95.items()},
                "mc_p5": sob_com.mc_p5,
                "mc_p50": sob_com.mc_p50,
                "mc_p95": sob_com.mc_p95,
                "mc_p95_menos_p5": disp_com,
                "emp_p5": emp_p5_com,
                "emp_p50": emp_p50_com,
                "emp_p95": emp_p95_com,
                "emp_p95_menos_p5": emp_p95_com - emp_p5_com,
                "cruza_umbral_3db": cruza_3db_oe3,
                "pct_muestras_pasa_3db": float(100.0 * np.mean(com_emp >= 3.0)),
                "he3": _test_he3(sob_com),
            },
            "param_supera_decisivo_y_res": bool(
                (disp_com > max(1.0, res_tot_com)) or (disp_eh > max(8.0, res_tot_eh)) or cruza_3db_oe3
            ),
        }

        for d in all_sims:
            todas_filas_muestras.append({k: v for k, v in d.items() if k != "s4p_path"})
            corridas_csv.append({
                "id_corrida": d["id_corrida"],
                "fecha": hoy,
                "objetivo": "OE3",
                "laminado": lam,
                "dimension": "2D",
                "eleccion_evaluada": f"w={d['w_um']:.2f}um|dDk={d['delta_dk']:+.3f}|rDf={d['rel_df']:+.3f}|Rz={d['rz_um']:.2f}|skew={d['skew_ps']:.2f}ps",
                "malla_nivel": nivel_malla,
                "fmax_GHz": fmax_ghz,
                "paso_MHz": paso_mhz,
                "correccion_causal_pasiva": d["correccion_causal_pasiva"],
                "version_CST": "N/A",
                "version_codigo": VERSION_CODIGO,
                "sha256_touchstone": d["sha256_touchstone"],
                "causalidad_ok": d["causalidad_ok"],
                "pasividad_ok": d["pasividad_ok"],
                "EH_mV": f"{float(d['EH_mV']):.6f}",
                "COM_dB": f"{float(d['COM_dB']):.6f}",
                "delta_EH_mV": f"{float(d['EH_mV']) - eh_ref:.6f}",
                "delta_COM_dB": f"{float(d['COM_dB']) - com_ref:.6f}",
                "falla_y_causa": "",
                "observaciones": f"IL26={d['il_nyq_db']:.4f}dB, Zdd={d['z_dd_ohm']:.2f}Ohm",
            })

    # Guardar tabla CSV de muestras OE3 y registro principal
    muestras_csv = DIR_OE3 / "muestras_oe3.csv"
    campos_m = list(todas_filas_muestras[0].keys())
    with muestras_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campos_m)
        w.writeheader()
        for row in todas_filas_muestras:
            w.writerow(row)
    registrar_corridas(corridas_csv, reemplazar_objetivo="OE3")

    # Hipótesis general
    forma_decisiva = any(
        res_oe2["anova_por_laminado"][l]["relevancia_vs_restot"]["global"] == "decisiva"
        for l in ("megtron6", "fr4")
    )
    param_decisiva = any(resumen_lam[l]["param_supera_decisivo_y_res"] for l in ("megtron6", "fr4"))
    hg_aceptada = bool(forma_decisiva or param_decisiva)

    he3_eh_ambos = all(resumen_lam[l]["sobol_EH"]["he3"]["cumple_he3"] for l in ("megtron6", "fr4"))
    he3_com_ambos = all(resumen_lam[l]["sobol_COM"]["he3"]["cumple_he3"] for l in ("megtron6", "fr4"))

    resumen = {
        "tiempo_total_s": time.perf_counter() - t0,
        "config_2d": {"nivel_malla": nivel_malla, "fmax_GHz": fmax_ghz, "paso_MHz": paso_mhz},
        "semillas": SEEDS_LAM,
        "por_laminado": resumen_lam,
        "veredictos_globales": {
            "he1_aceptada": all(res_oe1["por_laminado"][l]["he1_cumple_2d"] for l in ("megtron6", "fr4")),
            "he1_cumple_total_con_cst": all(res_oe1["por_laminado"][l]["he1_cumple_total"] for l in ("megtron6", "fr4")),
            "he2_aceptada": res_oe2["he2"]["he2_aceptada"],
            "he3_aceptada_eh_ambos": he3_eh_ambos,
            "he3_aceptada_com_ambos": he3_com_ambos,
            "hipotesis_general_aceptada": hg_aceptada,
            "forma_decisiva": forma_decisiva,
            "parametrica_decisiva": param_decisiva,
        },
    }
    (DIR_OE3 / "resumen_oe3.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")

    agregar_bitacora(
        "OE3",
        "Campaña LHS (200+50 por laminado), validación Q^2 e índices de Sobol",
        (
            f"- Configuración 2D operativa: `nivel={nivel_malla}, fmax={fmax_ghz} GHz, paso={paso_mhz} MHz`.\n"
            f"- Megtron 6: $Q^2(\\mathrm{{EH}}) = {resumen_lam['megtron6']['sobol_EH']['q2_val']:.4f}$, "
            f"$Q^2(\\mathrm{{COM}}) = {resumen_lam['megtron6']['sobol_COM']['q2_val']:.4f}$; "
            f"P5–P95 COM = `[{resumen_lam['megtron6']['sobol_COM']['emp_p5']:.3f}, {resumen_lam['megtron6']['sobol_COM']['emp_p95']:.3f}] dB`.\n"
            f"- FR-4: $Q^2(\\mathrm{{EH}}) = {resumen_lam['fr4']['sobol_EH']['q2_val']:.4f}$, "
            f"$Q^2(\\mathrm{{COM}}) = {resumen_lam['fr4']['sobol_COM']['q2_val']:.4f}$; "
            f"P5–P95 COM = `[{resumen_lam['fr4']['sobol_COM']['emp_p5']:.3f}, {resumen_lam['fr4']['sobol_COM']['emp_p95']:.3f}] dB`.\n"
            f"- Hipótesis general: **{'ACEPTADA' if hg_aceptada else 'RECHAZADA'}** (`forma_decisiva={forma_decisiva}`, `parametrica_decisiva={param_decisiva}`)."
        ),
    )
    return resumen


if __name__ == "__main__":
    r = ejecutar_oe3()
    print(json.dumps(r["veredictos_globales"], indent=2, ensure_ascii=False))
