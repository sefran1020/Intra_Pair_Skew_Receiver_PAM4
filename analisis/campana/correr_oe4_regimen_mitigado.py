"""Objetivo específico 4: régimen con desfase mitigado (0-4 ps) y umbral crítico de 3 dB."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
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
from campana.correr_oe3_sobol import (
    CACHE_COM,
    DIR_OE1,
    DIR_OE2,
    DIR_OE3,
    NOMBRES_VARS,
    VERSION_CODIGO,
    _guardar_json_atomico,
    _init_worker_baja_prioridad,
)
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
DIR_OE4 = RAIZ_PROY / "datos" / "campana" / "oe4"

SEEDS_OE4 = {
    "megtron6": {"train": 20261204, "val": 20261214},
    "fr4": {"train": 20261205, "val": 20261215},
}
SKEW_GRID_PS = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38, 39]


def _transformar_u_a_fisico_mitigado(
    u: np.ndarray,
    w_nom_um: float,
    rz_min_um: float,
    rz_max_um: float,
) -> np.ndarray:
    """Transforma U[0,1]^5 a variables físicas con desfase mitigado U[0, 4] ps."""
    u_arr = np.asarray(u, dtype=float)
    x = np.empty_like(u_arr)
    u0 = np.clip(u_arr[:, 0], 1e-6, 1.0 - 1e-6)
    x[:, 0] = norm.ppf(u0, loc=w_nom_um, scale=11.0)
    x[:, 1] = -0.22 + 0.44 * u_arr[:, 1]
    x[:, 2] = -0.10 + 0.20 * u_arr[:, 2]
    x[:, 3] = rz_min_um + (rz_max_um - rz_min_um) * u_arr[:, 3]
    x[:, 4] = 0.0 + 4.0 * u_arr[:, 4]
    return x


def _evaluar_muestra_oe4_2d(tarea: tuple) -> dict[str, object]:
    """Worker aislado para una configuración OE4 (muestra LHS o punto de umbral)."""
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
        modelo_dielectrico,
        modelo_rugosidad,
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
        modelo_dielectrico=modelo_dielectrico,
        modelo_rugosidad=modelo_rugosidad,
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
        "modelo_dielectrico": modelo_dielectrico,
        "modelo_rugosidad": modelo_rugosidad,
        "correccion_causal_pasiva": "si" if corr else "no",
        "sha256_touchstone": sha,
        "causalidad_ok": diag.causalidad_ok,
        "pasividad_ok": diag.pasividad_ok,
        "EH_mV": eh_mv,
        "il_nyq_db": il_nyq,
        "z_dd_ohm": fem.z_dd,
        "s4p_path": s4p_path_str,
    }


def _ejecutar_lote_oe4(tareas: list[tuple], etiqueta: str) -> list[dict[str, object]]:
    """Ejecuta tareas 2D y evaluación COM en Octave con checkpoint atómico y perfil térmico seguro."""
    ckpt_path = DIR_OE4 / "checkpoint_2d_oe4.json"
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
                futs = [pool.submit(_evaluar_muestra_oe4_2d, t) for t in sub]
                for fut in as_completed(futs):
                    res_item = fut.result()
                    resultados.append(res_item)
                    checkpoint_2d[str(res_item["id_corrida"])] = res_item
                _guardar_json_atomico(ckpt_path, checkpoint_2d)
                print(f"[OE4 2D] {etiqueta}: {len(resultados)}/{total_tandas}", flush=True)
                if ini + 25 < len(pendientes_2d):
                    time.sleep(5.0)
        time.sleep(10.0)
    else:
        print(f"[OE4 2D] {etiqueta}: {len(resultados)}/{len(tareas)} (desde checkpoint)", flush=True)

    resultados.sort(key=lambda d: int(d["idx"]))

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
            f"[OE4 COM] {etiqueta}: {min(ini + 25, len(rutas))}/{len(rutas)} (lote {dt_b:.1f}s)",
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


def _simular_tanda_lhs(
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
    """Prepara y ejecuta un bloque LHS en régimen de desfase mitigado (0-4 ps)."""
    p = PERFILES_LAMINADO[lam]
    x_phys = _transformar_u_a_fisico_mitigado(u_pts, w_nom_um, p.rz_min_um, p.rz_max_um)
    tareas = []
    for k, row in enumerate(x_phys):
        idx_m = offset_idx + k
        id_c = f"OE4_{lam}_{conjunto}_{idx_m:03d}"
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
            "djordjevic_1t",
            "huray",
            nivel_malla,
            fmax_ghz,
            paso_mhz,
            str(s4p_p),
        ))
    return _ejecutar_lote_oe4(tareas, f"{lam} {conjunto}")


def _interpolar_cruce_descendente(x: np.ndarray, y: np.ndarray, umbral: float = 3.0) -> float | None:
    """Devuelve el primer cruce descendente lineal donde y pasa de >= umbral a < umbral."""
    if len(x) == 0:
        return None
    if y[0] < umbral:
        return 0.0
    for i in range(len(x) - 1):
        y0, y1 = float(y[i]), float(y[i + 1])
        if y0 >= umbral > y1:
            frac = (umbral - y0) / (y1 - y0)
            return float(x[i] + frac * (x[i + 1] - x[i]))
    return None


def _reconstruir_envolvente_condicional_oe3_m6(w_nom_um: float) -> dict[str, object]:
    """Entrena el GP de OE3 en Megtron 6 y evalúa la banda P5-P95 condicional por nivel de desfase."""
    with (DIR_OE3 / "muestras_oe3.csv").open("r", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["laminado"] == "megtron6"]

    def _xy(bloque):
        x = np.array([[float(r[c]) for c in NOMBRES_VARS] for r in bloque], dtype=float)
        eh = np.array([float(r["EH_mV"]) for r in bloque], dtype=float)
        com = np.array([float(r["COM_dB"]) for r in bloque], dtype=float)
        return x, eh, com

    x_tr, eh_tr, com_tr = _xy([r for r in rows if r["conjunto"] == "train"])
    x_va, eh_val, com_val = _xy([r for r in rows if r["conjunto"] == "val"])

    m_com, nom_com, q2_com, rmse_com = ajustar_mejor_sustituto(x_tr, com_tr, x_va, com_val, seed=20261202 + 50)
    m_eh, nom_eh, q2_eh, rmse_eh = ajustar_mejor_sustituto(x_tr, eh_tr, x_va, eh_val, seed=20261202)

    p = PERFILES_LAMINADO["megtron6"]
    u4 = generar_muestras_lhs(4096, 4, seed=20261299)
    x_base = _transformar_u_a_fisico_mitigado(
        np.column_stack([u4, np.zeros(u4.shape[0])]),
        w_nom_um,
        p.rz_min_um,
        p.rz_max_um,
    )

    skew_fino = np.round(np.arange(0.0, 39.0 + 1e-9, 0.25), 4)
    p5_com, p50_com, p95_com, pct_pasa = [], [], [], []
    p5_eh, p50_eh, p95_eh = [], [], []
    for sk in skew_fino:
        x_eval = x_base.copy()
        x_eval[:, 4] = float(sk)
        yc = np.asarray(m_com.predict(x_eval), dtype=float)
        ye = np.asarray(m_eh.predict(x_eval), dtype=float)
        c5, c50, c95 = (float(v) for v in np.percentile(yc, [5.0, 50.0, 95.0]))
        e5, e50, e95 = (float(v) for v in np.percentile(ye, [5.0, 50.0, 95.0]))
        p5_com.append(c5)
        p50_com.append(c50)
        p95_com.append(c95)
        pct_pasa.append(float(100.0 * np.mean(yc >= 3.0)))
        p5_eh.append(e5)
        p50_eh.append(e50)
        p95_eh.append(e95)

    return {
        "modelo_com": nom_com,
        "q2_com_oe3": q2_com,
        "rmse_com_oe3": rmse_com,
        "modelo_eh": nom_eh,
        "q2_eh_oe3": q2_eh,
        "rmse_eh_oe3": rmse_eh,
        "n_cond": 4096,
        "skew_fino_ps": skew_fino.tolist(),
        "com_p5_db": p5_com,
        "com_p50_db": p50_com,
        "com_p95_db": p95_com,
        "pct_pasa_3db": pct_pasa,
        "eh_p5_mv": p5_eh,
        "eh_p50_mv": p50_eh,
        "eh_p95_mv": p95_eh,
    }


def ejecutar_oe4(nivel_malla: int = 5, fmax_ghz: int = 70, paso_mhz: int = 20) -> dict[str, object]:
    """Ejecuta el régimen mitigado (0-4 ps), el barrido de umbral crítico y contrasta HE4."""
    inicializar_registros()
    DIR_OE4.mkdir(parents=True, exist_ok=True)
    s4p_dir = DIR_OE4 / "s4p"
    s4p_dir.mkdir(parents=True, exist_ok=True)

    hoy = datetime.now().strftime("%Y-%m-%d")
    t0 = time.perf_counter()

    res_oe1 = json.loads((DIR_OE1 / "resumen_oe1.json").read_text(encoding="utf-8"))
    res_oe2 = json.loads((DIR_OE2 / "resumen_oe2.json").read_text(encoding="utf-8"))
    res_oe3 = json.loads((DIR_OE3 / "resumen_oe3.json").read_text(encoding="utf-8"))

    resumen_lam: dict[str, object] = {}
    todas_filas_muestras: list[dict[str, object]] = []
    corridas_csv: list[dict[str, object]] = []
    w_nom_map: dict[str, float] = {}

    for lam in ("megtron6", "fr4"):
        p = PERFILES_LAMINADO[lam]
        w_nom_um = ajustar_ancho_diferencial(100.0, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6, eps_r=p.dk_ancla, nivel_malla=4) * 1e6
        w_nom_map[lam] = w_nom_um

        ref_nom = res_oe1["por_laminado"][lam]["ref_2d_m5_70g_10m"]
        eh_ref = float(ref_nom["EH_mV"])
        com_ref = float(ref_nom["COM_dB"])
        res_tot_eh = float(res_oe1["por_laminado"][lam]["resolucion_total_EH_mV"])
        res_tot_com = float(res_oe1["por_laminado"][lam]["resolucion_total_COM_dB"])

        u_tr = generar_muestras_lhs(120, 5, seed=SEEDS_OE4[lam]["train"])
        u_val = generar_muestras_lhs(30, 5, seed=SEEDS_OE4[lam]["val"])

        sims_tr = _simular_tanda_lhs(lam, "train", u_tr, w_nom_um, nivel_malla, fmax_ghz, paso_mhz, s4p_dir, offset_idx=0)
        sims_val = _simular_tanda_lhs(lam, "val", u_val, w_nom_um, nivel_malla, fmax_ghz, paso_mhz, s4p_dir, offset_idx=0)

        def _xy(sims: list[dict[str, object]]):
            x = np.array([[d["w_um"], d["delta_dk"], d["rel_df"], d["rz_um"], d["skew_ps"]] for d in sims], dtype=float)
            eh = np.array([float(d["EH_mV"]) for d in sims], dtype=float)
            com = np.array([float(d["COM_dB"]) for d in sims], dtype=float)
            return x, eh, com

        x_tr, eh_tr, com_tr = _xy(sims_tr)
        x_val, eh_val, com_val = _xy(sims_val)

        def _aceptable_dual(q2: float, rmse: float, lim_rmse: float) -> bool:
            return bool(q2 >= 0.90 or (q2 >= 0.75 and rmse <= lim_rmse))

        def _siguiente_tanda_en_ckpt(offset_idx: int) -> bool:
            ckpt_p = DIR_OE4 / "checkpoint_2d_oe4.json"
            if not ckpt_p.exists():
                return False
            ck = json.loads(ckpt_p.read_text(encoding="utf-8"))
            return f"OE4_{lam}_train_{offset_idx:03d}" in ck

        historial_sustituto: list[dict[str, object]] = []
        tanda = 0
        prev_q2_eh: float | None = None
        prev_q2_com: float | None = None
        while tanda <= 2:
            m_eh, nom_eh, q2_eh, rmse_eh = ajustar_mejor_sustituto(x_tr, eh_tr, x_val, eh_val, seed=SEEDS_OE4[lam]["train"])
            m_com, nom_com, q2_com, rmse_com = ajustar_mejor_sustituto(x_tr, com_tr, x_val, com_val, seed=SEEDS_OE4[lam]["train"] + 50)
            historial_sustituto.append({
                "n_train": len(sims_tr),
                "modelo_eh": nom_eh,
                "q2_eh": float(q2_eh),
                "rmse_eh": float(rmse_eh),
                "modelo_com": nom_com,
                "q2_com": float(q2_com),
                "rmse_com": float(rmse_com),
            })
            dual_ok = _aceptable_dual(q2_eh, rmse_eh, 0.50) and _aceptable_dual(q2_com, rmse_com, 0.10)
            sig_en_ckpt = _siguiente_tanda_en_ckpt(len(sims_tr)) if tanda < 2 else False

            if q2_eh >= 0.90 and q2_com >= 0.90 and not sig_en_ckpt:
                break
            if (
                tanda >= 1
                and dual_ok
                and prev_q2_eh is not None
                and prev_q2_com is not None
                and abs(q2_eh - prev_q2_eh) < 0.03
                and abs(q2_com - prev_q2_com) < 0.03
                and not sig_en_ckpt
            ):
                break
            if tanda == 2:
                if dual_ok:
                    break
                raise RuntimeError(
                    f"Criterio dual incumplido tras ampliacion en {lam} (OE4): "
                    f"EH Q2={q2_eh:.4f} (RMSE={rmse_eh:.4f}), COM Q2={q2_com:.4f} (RMSE={rmse_com:.4f})"
                )

            prev_q2_eh, prev_q2_com = float(q2_eh), float(q2_com)
            tanda += 1
            u_ext = generar_muestras_lhs(80, 5, seed=20261240 + (0 if lam == "megtron6" else 10) + tanda)
            sims_ext = _simular_tanda_lhs(lam, "train", u_ext, w_nom_um, nivel_malla, fmax_ghz, paso_mhz, s4p_dir, offset_idx=len(sims_tr))
            sims_tr.extend(sims_ext)
            x_tr, eh_tr, com_tr = _xy(sims_tr)

        criterio_aceptacion = (
            "Q2>=0.90" if (q2_eh >= 0.90 and q2_com >= 0.90) else "dual_baja_varianza_RMSE_acotado"
        )

        def _fn_fisico_mit(u_sob: np.ndarray, wn: float = w_nom_um, rmin: float = p.rz_min_um, rmax: float = p.rz_max_um) -> np.ndarray:
            return _transformar_u_a_fisico_mitigado(u_sob, wn, rmin, rmax)

        sob_eh = estimar_sobol_saltelli(
            modelo=m_eh,
            transformar_fn=_fn_fisico_mit,
            nombres_variables=NOMBRES_VARS,
            nombre_metrica="EH_mV",
            modelo_nombre=nom_eh,
            q2_val=q2_eh,
            rmse_val=rmse_eh,
            n_train=len(sims_tr),
            n_val=len(sims_val),
            n_base=32768,
            n_boot=500,
            seed=SEEDS_OE4[lam]["train"],
        )
        sob_com = estimar_sobol_saltelli(
            modelo=m_com,
            transformar_fn=_fn_fisico_mit,
            nombres_variables=NOMBRES_VARS,
            nombre_metrica="COM_dB",
            modelo_nombre=nom_com,
            q2_val=q2_com,
            rmse_val=rmse_com,
            n_train=len(sims_tr),
            n_val=len(sims_val),
            n_base=32768,
            n_boot=500,
            seed=SEEDS_OE4[lam]["train"] + 77,
        )

        all_sims = sims_tr + sims_val
        eh_emp = np.array([float(d["EH_mV"]) for d in all_sims], dtype=float)
        com_emp = np.array([float(d["COM_dB"]) for d in all_sims], dtype=float)
        emp_p5_eh, emp_p50_eh, emp_p95_eh = (float(v) for v in np.percentile(eh_emp, [5, 50, 95]))
        emp_p5_com, emp_p50_com, emp_p95_com = (float(v) for v in np.percentile(com_emp, [5, 50, 95]))
        span_mit_eh = emp_p95_eh - emp_p5_eh
        span_mit_com = emp_p95_com - emp_p5_com

        span_oe2_eh = float(res_oe2["anova_por_laminado"][lam]["EH_mV"]["span_global"])
        span_oe2_com = float(res_oe2["anova_por_laminado"][lam]["COM_dB"]["span_global"])
        span_oe3_eh = float(res_oe3["por_laminado"][lam]["sobol_EH"]["emp_p95_menos_p5"])
        span_oe3_com = float(res_oe3["por_laminado"][lam]["sobol_COM"]["emp_p95_menos_p5"])

        def _check_rz_vs_dk(sob) -> dict[str, object]:
            st_rz = float(sob.st["rz_um"])
            st_dk = float(sob.st["delta_dk"])
            rz_lo, rz_hi = float(sob.st_ic95["rz_um"][0]), float(sob.st_ic95["rz_um"][1])
            dk_lo, dk_hi = float(sob.st_ic95["delta_dk"][0]), float(sob.st_ic95["delta_dk"][1])
            return {
                "st_rz": st_rz,
                "st_dk": st_dk,
                "ic95_rz": [rz_lo, rz_hi],
                "ic95_dk": [dk_lo, dk_hi],
                "rz_mayor_que_dk": bool(st_rz > st_dk),
                "rz_supera_dk_sin_solape": bool(st_rz > st_dk and rz_lo > dk_hi),
            }

        resumen_lam[lam] = {
            "w_nom_um": w_nom_um,
            "n_train": len(sims_tr),
            "n_val": len(sims_val),
            "criterio_aceptacion": criterio_aceptacion,
            "historial_convergencia_sustituto": historial_sustituto,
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
                "mc_p95_menos_p5": float(sob_eh.mc_p95 - sob_eh.mc_p5),
                "emp_p5": emp_p5_eh,
                "emp_p50": emp_p50_eh,
                "emp_p95": emp_p95_eh,
                "emp_p95_menos_p5": span_mit_eh,
                "span_oe2_forma": span_oe2_eh,
                "span_oe3_sin_mitigar": span_oe3_eh,
                "razon_forma_sobre_param_mitigada": float(span_oe2_eh / max(span_mit_eh, 1e-12)),
                "forma_iguala_o_supera_param_mitigada": bool(span_oe2_eh >= span_mit_eh),
                "reduccion_dispersion_vs_oe3_pct": float(100.0 * (1.0 - span_mit_eh / max(span_oe3_eh, 1e-12))),
                "res_tot_eh_mv": res_tot_eh,
                "rz_vs_dk": _check_rz_vs_dk(sob_eh),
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
                "mc_p95_menos_p5": float(sob_com.mc_p95 - sob_com.mc_p5),
                "emp_p5": emp_p5_com,
                "emp_p50": emp_p50_com,
                "emp_p95": emp_p95_com,
                "emp_p95_menos_p5": span_mit_com,
                "span_oe2_forma": span_oe2_com,
                "span_oe3_sin_mitigar": span_oe3_com,
                "razon_forma_sobre_param_mitigada": float(span_oe2_com / max(span_mit_com, 1e-12)),
                "forma_iguala_o_supera_param_mitigada": bool(span_oe2_com >= span_mit_com),
                "reduccion_dispersion_vs_oe3_pct": float(100.0 * (1.0 - span_mit_com / max(span_oe3_com, 1e-12))),
                "pct_muestras_pasa_3db": float(100.0 * np.mean(com_emp >= 3.0)),
                "res_tot_com_db": res_tot_com,
                "rz_vs_dk": _check_rz_vs_dk(sob_com),
            },
        }

        for d in all_sims:
            todas_filas_muestras.append({k: v for k, v in d.items() if k != "s4p_path"})
            corridas_csv.append({
                "id_corrida": d["id_corrida"],
                "fecha": hoy,
                "objetivo": "OE4",
                "laminado": lam,
                "dimension": "2D",
                "eleccion_evaluada": f"mit0-4ps|w={d['w_um']:.2f}um|dDk={d['delta_dk']:+.3f}|rDf={d['rel_df']:+.3f}|Rz={d['rz_um']:.2f}|skew={d['skew_ps']:.2f}ps",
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
                "observaciones": f"OE4_mitigado_LHS IL26={d['il_nyq_db']:.4f}dB, Zdd={d['z_dd_ohm']:.2f}Ohm",
            })

    # Parte 1B: Barrido determinista de umbral crítico (42 corridas en Megtron 6)
    p_m6 = PERFILES_LAMINADO["megtron6"]
    w_m6 = w_nom_map["megtron6"]
    ref_m6 = res_oe1["por_laminado"]["megtron6"]["ref_2d_m5_70g_10m"]
    eh_ref_m6 = float(ref_m6["EH_mV"])
    com_ref_m6 = float(ref_m6["COM_dB"])
    res_tot_com_m6 = float(res_oe1["por_laminado"]["megtron6"]["resolucion_total_COM_dB"])

    barrido_tareas = []
    for variante, mod_diel, mod_rug in (
        ("nom", "djordjevic_1t", "huray"),
        ("peorforma", "tabulado", "gradiente"),
    ):
        for k, sk_ps in enumerate(SKEW_GRID_PS):
            id_c = f"OE4_megtron6_umbral_{variante}_{k:02d}"
            s4p_p = s4p_dir / f"{id_c}.s4p"
            barrido_tareas.append((
                id_c,
                "megtron6",
                f"umbral_{variante}",
                k,
                float(w_m6),
                0.0,
                0.0,
                float(p_m6.rz_nom_um),
                float(sk_ps),
                mod_diel,
                mod_rug,
                nivel_malla,
                fmax_ghz,
                paso_mhz,
                str(s4p_p),
            ))

    sims_nom = _ejecutar_lote_oe4(barrido_tareas[: len(SKEW_GRID_PS)], "megtron6 umbral_nom")
    sims_peor = _ejecutar_lote_oe4(barrido_tareas[len(SKEW_GRID_PS) :], "megtron6 umbral_peorforma")
    sims_barrido = sims_nom + sims_peor

    for d in sims_barrido:
        corridas_csv.append({
            "id_corrida": d["id_corrida"],
            "fecha": hoy,
            "objetivo": "OE4",
            "laminado": "megtron6",
            "dimension": "2D",
            "eleccion_evaluada": f"{d['conjunto']}|{d['modelo_rugosidad']}+{d['modelo_dielectrico']}|skew={d['skew_ps']:.1f}ps",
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
            "delta_EH_mV": f"{float(d['EH_mV']) - eh_ref_m6:.6f}",
            "delta_COM_dB": f"{float(d['COM_dB']) - com_ref_m6:.6f}",
            "falla_y_causa": "",
            "observaciones": f"OE4_umbral_3dB IL26={d['il_nyq_db']:.4f}dB, Zdd={d['z_dd_ohm']:.2f}Ohm",
        })

    # Guardar CSVs de OE4 y registro maestro
    muestras_csv = DIR_OE4 / "muestras_oe4.csv"
    campos_m = list(todas_filas_muestras[0].keys())
    with muestras_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campos_m)
        w.writeheader()
        for row in todas_filas_muestras:
            w.writerow(row)

    barrido_csv = DIR_OE4 / "barrido_umbral_oe4.csv"
    campos_b = [k for k in sims_barrido[0].keys() if k != "s4p_path"]
    with barrido_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=campos_b)
        w.writeheader()
        for d in sims_barrido:
            w.writerow({k: v for k, v in d.items() if k != "s4p_path"})

    registrar_corridas(corridas_csv, reemplazar_objetivo="OE4")

    # Envolvente condicional GP de OE3 y cruces de umbral crítico (3.0 dB COM)
    env_cond = _reconstruir_envolvente_condicional_oe3_m6(w_m6)
    sk_arr = np.array([float(d["skew_ps"]) for d in sims_nom], dtype=float)
    com_nom_arr = np.array([float(d["COM_dB"]) for d in sims_nom], dtype=float)
    eh_nom_arr = np.array([float(d["EH_mV"]) for d in sims_nom], dtype=float)
    com_peor_arr = np.array([float(d["COM_dB"]) for d in sims_peor], dtype=float)
    eh_peor_arr = np.array([float(d["EH_mV"]) for d in sims_peor], dtype=float)

    sk_fino = np.asarray(env_cond["skew_fino_ps"], dtype=float)
    p5_fino = np.asarray(env_cond["com_p5_db"], dtype=float)
    p50_fino = np.asarray(env_cond["com_p50_db"], dtype=float)
    peor_interp = np.interp(sk_fino, sk_arr, com_peor_arr)
    com_conservador = peor_interp - res_tot_com_m6 - (p50_fino - p5_fino)

    umbral_m6 = {
        "skew_grid_ps": sk_arr.tolist(),
        "com_nom_db": com_nom_arr.tolist(),
        "eh_nom_mv": eh_nom_arr.tolist(),
        "com_peorforma_db": com_peor_arr.tolist(),
        "eh_peorforma_mv": eh_peor_arr.tolist(),
        "envolvente_condicional_oe3": env_cond,
        "com_conservador_total_db": com_conservador.tolist(),
        "skew_crit_nom_3db_ps": _interpolar_cruce_descendente(sk_arr, com_nom_arr, 3.0),
        "skew_crit_peorforma_3db_ps": _interpolar_cruce_descendente(sk_arr, com_peor_arr, 3.0),
        "skew_crit_p5_tol_3db_ps": _interpolar_cruce_descendente(sk_fino, p5_fino, 3.0),
        "skew_crit_conservador_total_ps": _interpolar_cruce_descendente(sk_fino, com_conservador, 3.0),
    }

    # Parte 1C: Regla de decisión exacta de HE4
    cond_a_com = any(resumen_lam[l]["sobol_COM"]["forma_iguala_o_supera_param_mitigada"] for l in ("megtron6", "fr4"))
    cond_a_eh = any(resumen_lam[l]["sobol_EH"]["forma_iguala_o_supera_param_mitigada"] for l in ("megtron6", "fr4"))
    cond_a_alguna = bool(cond_a_com or cond_a_eh)

    cond_b_com_ambos = all(resumen_lam[l]["sobol_COM"]["rz_vs_dk"]["rz_supera_dk_sin_solape"] for l in ("megtron6", "fr4"))
    cond_b_eh_ambos = all(resumen_lam[l]["sobol_EH"]["rz_vs_dk"]["rz_supera_dk_sin_solape"] for l in ("megtron6", "fr4"))
    cond_b_ambas_metricas = bool(cond_b_com_ambos and cond_b_eh_ambos)

    he4_regla = {
        "cond_A_forma_supera_param_COM": bool(cond_a_com),
        "cond_A_forma_supera_param_EH": bool(cond_a_eh),
        "cond_A_forma_supera_param_al_menos_un_laminado": cond_a_alguna,
        "cond_B_rz_supera_dk_sin_solape_COM_ambos": bool(cond_b_com_ambos),
        "cond_B_rz_supera_dk_sin_solape_EH_ambos": bool(cond_b_eh_ambos),
        "cond_B_rz_supera_dk_sin_solape_ambas_metricas": cond_b_ambas_metricas,
        "he4_aceptada_com": bool(cond_a_com and cond_b_com_ambos),
        "he4_aceptada_estricta_ambas": bool(cond_a_alguna and cond_b_ambas_metricas),
    }

    resumen = {
        "tiempo_total_s": time.perf_counter() - t0,
        "config_2d": {"nivel_malla": nivel_malla, "fmax_GHz": fmax_ghz, "paso_MHz": paso_mhz},
        "semillas_oe4": SEEDS_OE4,
        "total_corridas_oe4": len(corridas_csv),
        "por_laminado": resumen_lam,
        "umbral_critico_megtron6": umbral_m6,
        "he4": he4_regla,
    }
    _guardar_json_atomico(DIR_OE4 / "resumen_oe4.json", resumen)

    agregar_bitacora(
        "OE4",
        "Régimen con desfase mitigado (0-4 ps) y barrido de umbral crítico de 3 dB",
        (
            f"- Total de corridas OE4 ejecutadas: **{len(corridas_csv)}** (`300` LHS `0-4 ps` + `42` umbral en Megtron 6).\n"
            f"- Megtron 6 (`0-4 ps`): $Q^2(\\mathrm{{EH}})={resumen_lam['megtron6']['sobol_EH']['q2_val']:.4f}$, "
            f"$Q^2(\\mathrm{{COM}})={resumen_lam['megtron6']['sobol_COM']['q2_val']:.4f}$; "
            f"P5-P95 COM = `{resumen_lam['megtron6']['sobol_COM']['emp_p95_menos_p5']:.3f} dB` (vs forma `1.118 dB`), "
            f"$S_T(R_z)={resumen_lam['megtron6']['sobol_COM']['st']['rz_um']:.4f}$ vs $S_T(\\Delta D_k)={resumen_lam['megtron6']['sobol_COM']['st']['delta_dk']:.4f}$.\n"
            f"- FR-4 (`0-4 ps`): $Q^2(\\mathrm{{EH}})={resumen_lam['fr4']['sobol_EH']['q2_val']:.4f}$, "
            f"$Q^2(\\mathrm{{COM}})={resumen_lam['fr4']['sobol_COM']['q2_val']:.4f}$; "
            f"P5-P95 COM = `{resumen_lam['fr4']['sobol_COM']['emp_p95_menos_p5']:.3f} dB` (vs forma `8.347 dB`), "
            f"$S_T(R_z)={resumen_lam['fr4']['sobol_COM']['st']['rz_um']:.4f}$ vs $S_T(\\Delta D_k)={resumen_lam['fr4']['sobol_COM']['st']['delta_dk']:.4f}$.\n"
            f"- Umbrales críticos de desfase en Megtron 6 (`COM = 3.0 dB`): nominal `{umbral_m6['skew_crit_nom_3db_ps']}`, "
            f"peor forma `{umbral_m6['skew_crit_peorforma_3db_ps']}`, P5 tolerancias `{umbral_m6['skew_crit_p5_tol_3db_ps']}`, "
            f"conservador combinado `{umbral_m6['skew_crit_conservador_total_ps']}` ps.\n"
            f"- Veredicto `HE4`: `he4_aceptada_com={he4_regla['he4_aceptada_com']}`, "
            f"`he4_aceptada_estricta_ambas={he4_regla['he4_aceptada_estricta_ambas']}`."
        ),
    )
    return resumen


if __name__ == "__main__":
    r = ejecutar_oe4()
    print(json.dumps(
        {
            "total_corridas_oe4": r["total_corridas_oe4"],
            "he4": r["he4"],
            "umbral_ps": {
                k: r["umbral_critico_megtron6"][k]
                for k in (
                    "skew_crit_nom_3db_ps",
                    "skew_crit_peorforma_3db_ps",
                    "skew_crit_p5_tol_3db_ps",
                    "skew_crit_conservador_total_ps",
                )
            },
        },
        indent=2,
        ensure_ascii=False,
    ))
