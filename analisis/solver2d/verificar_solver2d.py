"""Script de verificación completa del solver 2D (fase 13) con cruce en COM 3.70 / Octave."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np

from entorno import OCTAVE_CLI
from solver2d import (
    C0,
    GeometriaStripline,
    PERFILES_LAMINADO,
    ajustar_ancho_diferencial,
    capacitancia_compleja_erd_analitica,
    capacitancia_compleja_erd_fem_interpolada,
    evaluar_dielectrico,
    exportar_s4p,
    ojo_estadistico_pam4,
    resolver_capacitancia_compleja_erd_fem,
    resolver_seccion_2d,
    rq_a_rz_triangular,
    simular_linea_250mm,
    solucion_cohn_delgada,
)

RAIZ_SOLVER = Path(__file__).resolve().parent
DIR_COM_PRUEBA = RAIZ_SOLVER.parent / "com" / "prueba"
DIR_SALIDA = RAIZ_SOLVER / "resultados_verificacion"


def correr_octave_com(s4p_path: Path, out_dir: Path, etiqueta: str) -> dict[str, dict[str, float]]:
    """Ejecuta COM 3.70 en GNU Octave sobre un .s4p y extrae caso 1 y caso 2."""
    if not OCTAVE_CLI.exists():
        raise FileNotFoundError(f"No se encontró octave-cli en {OCTAVE_CLI}; defina OCTAVE_CLI")

    work_dir = out_dir.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    # Limpiar posibles resultados previos de esa etiqueta
    for f in out_dir.glob("*.csv"):
        f.unlink()

    excel_src = DIR_COM_PRUEBA / "config_KR_d3p1.xlsx"
    excel_dst = work_dir / "config_KR_d3p1.xlsx"
    if not excel_dst.exists():
        shutil.copy2(excel_src, excel_dst)

    m_script = work_dir / f"correr_{etiqueta}.m"
    out_dir_str = str(out_dir).replace("\\", "/") + "/"
    com_prueba_str = str(DIR_COM_PRUEBA).replace("\\", "/")
    s4p_str = str(s4p_path).replace("\\", "/")

    m_script.write_text(
        "\n".join(
            [
                "pkg load io;",
                f"addpath('{com_prueba_str}');",
                "graphics_toolkit('gnuplot');",
                "set(0, 'defaultfigurevisible', 'off');",
                "[~, ~, parameter] = xlsread('config_KR_d3p1.xlsx', 'COM_Settings');",
                "save('-v7', 'config_KR_d3p1.mat', 'parameter');",
                "t0 = tic;",
                f"com_ieee8023_93a_370('config_KR_d3p1.mat', 0, 0, '{s4p_str}', "
                f"'OP.DISPLAY_WINDOW', '0', 'OP.RESULT_DIR', '{out_dir_str}');",
                "fprintf('Tiempo_Octave_s=%.2f\\n', toc(t0));",
            ]
        )
        + "\n",
        encoding="ascii",
    )

    proc = subprocess.run(
        [str(OCTAVE_CLI), "--no-gui", "--quiet", str(m_script)],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    (work_dir / f"log_{etiqueta}.txt").write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")

    casos: dict[str, dict[str, float]] = {}
    for caso in ("case1", "case2"):
        csvs = list(out_dir.glob(f"*_{caso}_results.csv"))
        if not csvs:
            raise RuntimeError(f"No se generó CSV para {caso} en {out_dir}")
        with csvs[0].open("r", encoding="utf-8", newline="") as fh:
            fila = next(csv.DictReader(fh))
        casos[caso] = {
            "com_db": float(fila["COM_dB"]),
            "erl_db": float(fila["ERL"]),
            "der_thresh": float(fila["DER_thresh"]),
            "il_nyq_com_db": float(fila["IL_dB_channel_only_at_Fnq"]),
            "veo_mv": float(fila["VEO_mV"]),
        }
    return casos


def main() -> None:
    DIR_SALIDA.mkdir(parents=True, exist_ok=True)
    resumen: dict[str, object] = {}

    # 1. Geometrías nominales de verificación (~100 Ohm a f_ancla, t=18 um, s=150 um, h1=h2=100 um)
    w_m6 = ajustar_ancho_diferencial(100.0, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6, eps_r=3.34, nivel_malla=4)
    w_fr4 = ajustar_ancho_diferencial(100.0, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6, eps_r=4.59, nivel_malla=4)
    geom_m6 = GeometriaStripline(w=w_m6, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6)
    geom_fr4 = GeometriaStripline(w=w_fr4, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6)
    resumen["geometrias_nominales_um"] = {
        "megtron6": {"w": w_m6 * 1e6, "s": 150.0, "t": 18.0, "h1": 100.0, "h2": 100.0},
        "fr4": {"w": w_fr4 * 1e6, "s": 150.0, "t": 18.0, "h1": 100.0, "h2": 100.0},
    }

    # 2. Velocidad de fase exacta
    vp_res = {}
    for eps_r in (1.0, 3.34, 3.45, 4.59):
        r = resolver_seccion_2d(geom_m6, eps_r=eps_r, nivel_malla=3, calcular_factores_a=False)
        vp_esp = C0 / np.sqrt(eps_r)
        vp_res[str(eps_r)] = {
            "err_rel_dd": abs(r.vp_dd - vp_esp) / vp_esp,
            "err_rel_cc": abs(r.vp_cc - vp_esp) / vp_esp,
        }
    resumen["velocidad_de_fase"] = vp_res

    # 3. Solución analítica de Cohn (1955)
    t_del = 0.005e-6
    zdd_c, zcc_c = solucion_cohn_delgada(150e-6, 150e-6, 200e-6 + t_del, 3.34)
    r_cohn = resolver_seccion_2d(
        GeometriaStripline(w=150e-6, s=150e-6, t=t_del, h1=100e-6, h2=100e-6),
        eps_r=3.34,
        nivel_malla=5,
        calcular_factores_a=False,
    )
    resumen["cohn_1955"] = {
        "z_dd_cohn": zdd_c,
        "z_dd_fem": r_cohn.z_dd,
        "err_pct_dd": (r_cohn.z_dd - zdd_c) / zdd_c * 100.0,
        "z_cc_cohn": zcc_c,
        "z_cc_fem": r_cohn.z_cc,
        "err_pct_cc": (r_cohn.z_cc - zcc_c) / zcc_c * 100.0,
    }

    # 4. Convergencia de malla niveles 1..6 para Megtron 6 y FR-4 (250 mm, djordjevic_1t + huray, rq=0.404 um)
    f_hz = np.arange(0.0, 50.0e9 + 1e6, 10e6)
    idx_nyq = int(np.argmin(np.abs(f_hz - 26.5625e9)))
    filas_conv = []
    res_fem_n4 = {}
    s4p_com_paths = {}

    for lam, geom, dk in (("megtron6", geom_m6, 3.34), ("fr4", geom_fr4, 4.59)):
        prev_il, prev_eh = None, None
        for lvl in range(1, 7):
            t0 = time.perf_counter()
            res = resolver_seccion_2d(geom, eps_r=dk, nivel_malla=lvl)
            dt_fem = time.perf_counter() - t0
            lin = simular_linea_250mm(
                res, f_hz, laminado=lam, modelo_dielectrico="djordjevic_1t", modelo_rugosidad="huray", rq_um=0.404
            )
            il_nyq = float(-20.0 * np.log10(np.abs(lin.sdd21[idx_nyq])))
            eh = ojo_estadistico_pam4(f_hz, lin.sdd21)
            d_il = None if prev_il is None else il_nyq - prev_il
            d_eh = None if prev_eh is None else eh - prev_eh
            prev_il, prev_eh = il_nyq, eh
            filas_conv.append(
                {
                    "laminado": lam,
                    "nivel": lvl,
                    "n_nodos": res.n_nodos,
                    "n_triangulos": res.n_triangulos,
                    "tiempo_fem_s": round(dt_fem, 4),
                    "z_dd_ohm": round(res.z_dd, 4),
                    "z_cc_ohm": round(res.z_cc, 4),
                    "a_dd_tot_inv_m": round(sum(res.factores_a_dd.values()), 2),
                    "il_nyq_db": round(il_nyq, 5),
                    "eh_mv": round(eh, 4),
                    "delta_il_db": "" if d_il is None else round(d_il, 5),
                    "delta_eh_mv": "" if d_eh is None else round(d_eh, 4),
                }
            )
            if lvl == 4:
                res_fem_n4[lam] = res
            if lam == "megtron6" and lvl in (4, 5):
                p_s4p = DIR_SALIDA / "com_octave" / f"m6_250mm_lvl{lvl}.s4p"
                exportar_s4p(p_s4p, f_hz, lin.s_4p, comentario=f"Megtron 6 250mm nivel {lvl} Huray Rq=0.404um")
                s4p_com_paths[lvl] = p_s4p

    with (DIR_SALIDA / "convergencia_malla.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(filas_conv[0].keys()))
        writer.writeheader()
        writer.writerows(filas_conv)

    # 5. Frontera lateral (5*H vs 8*H en nivel 4)
    h_tot = geom_m6.altura_total
    r5 = resolver_seccion_2d(
        GeometriaStripline(geom_m6.w, geom_m6.s, geom_m6.t, geom_m6.h1, geom_m6.h2, d_lat=5.0 * h_tot),
        eps_r=3.34,
        nivel_malla=4,
    )
    r8 = resolver_seccion_2d(
        GeometriaStripline(geom_m6.w, geom_m6.s, geom_m6.t, geom_m6.h1, geom_m6.h2, d_lat=8.0 * h_tot),
        eps_r=3.34,
        nivel_malla=4,
    )
    resumen["frontera_lateral"] = {
        "z_dd_5H": r5.z_dd,
        "z_dd_8H": r8.z_dd,
        "diff_rel_zdd": abs(r5.z_dd - r8.z_dd) / r8.z_dd,
    }

    # 6. Comparación ERD analítica (4 caras) vs FEM 2D interpolada
    f_70 = np.arange(0.0, 70.0e9 + 1e6, 10e6)
    eps_d_m6 = evaluar_dielectrico(f_70, "megtron6", "djordjevic_1t")
    erd_dk = PERFILES_LAMINADO["megtron6"].erd_dk_mult * 3.34
    erd_df = PERFILES_LAMINADO["megtron6"].erd_df
    c_ana = capacitancia_compleja_erd_analitica(
        eps_d_m6, res_fem_n4["megtron6"].c_dd_vac, res_fem_n4["megtron6"].factores_a_dd, 0.404, erd_dk, erd_df
    )
    c_fem, _ = capacitancia_compleja_erd_fem_interpolada(
        geom_m6, eps_d_m6, rq_um=0.404, erd_dk=erd_dk, erd_df=erd_df, nivel_malla=4
    )
    idx_26 = int(np.argmin(np.abs(f_70 - 26.5625e9)))
    resumen["contraste_erd_26_56ghz"] = {
        "err_rel_re_pct": float(abs(c_ana[idx_26].real - c_fem[idx_26].real) / abs(c_fem[idx_26].real) * 100.0),
        "err_rel_im_pct": float(abs(c_ana[idx_26].imag - c_fem[idx_26].imag) / abs(c_fem[idx_26].imag) * 100.0),
    }

    # 7. Factorial completo de 24 configuraciones (0-70 GHz, paso 10 MHz)
    filas_24 = []
    idx_nyq_70 = int(np.argmin(np.abs(f_70 - 26.5625e9)))
    for lam in ("megtron6", "fr4"):
        res_fem = res_fem_n4[lam]
        for m_diel in ("djordjevic_1t", "djordjevic_2t", "tabulado"):
            for m_rug in ("hammerstad", "huray", "gradiente", "erd"):
                t0 = time.perf_counter()
                lin = simular_linea_250mm(
                    res_fem, f_70, laminado=lam, modelo_dielectrico=m_diel, modelo_rugosidad=m_rug, rq_um=0.404
                )
                dt_l = time.perf_counter() - t0
                il_nyq = float(-20.0 * np.log10(np.abs(lin.sdd21[idx_nyq_70])))
                eh = ojo_estadistico_pam4(f_70, lin.sdd21)
                filas_24.append(
                    {
                        "laminado": lam,
                        "dielectrico": m_diel,
                        "rugosidad": m_rug,
                        "il_nyq_db": round(il_nyq, 5),
                        "eh_mv": round(eh, 4),
                        "max_sv": lin.max_valor_singular,
                        "max_rec": lin.max_asim_reciprocidad,
                        "tiempo_s": round(dt_l, 4),
                    }
                )

    with (DIR_SALIDA / "pasividad_24_configs.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(filas_24[0].keys()))
        writer.writeheader()
        writer.writerows(filas_24)

    resumen["factorial_24"] = {
        "max_valor_singular_global": max(f["max_sv"] for f in filas_24),
        "max_asim_reciprocidad_global": max(f["max_rec"] for f in filas_24),
    }

    # 8. Verificación de extremo a extremo en COM 3.70 bajo GNU Octave (niveles 4 y 5)
    com_n4 = correr_octave_com(s4p_com_paths[4], DIR_SALIDA / "com_octave" / "salidas_n4", "lvl4")
    com_n5 = correr_octave_com(s4p_com_paths[5], DIR_SALIDA / "com_octave" / "salidas_n5", "lvl5")
    resumen["com_octave_megtron6"] = {
        "nivel_4": com_n4,
        "nivel_5": com_n5,
        "delta_com_case1_db": abs(com_n5["case1"]["com_db"] - com_n4["case1"]["com_db"]),
        "delta_com_case2_db": abs(com_n5["case2"]["com_db"] - com_n4["case2"]["com_db"]),
    }

    (DIR_SALIDA / "verificacion_resumen.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(resumen, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
