"""Pruebas automatizadas del solver 2D y la cadena de propagación (fase 13)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest

from solver2d import (
    C0,
    GeometriaStripline,
    PERFILES_LAMINADO,
    ajustar_ancho_diferencial,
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

# Geometría nominal de prueba ~100 Ohm diferenciales (h1=h2=100 um, t=18 um, s=150 um)
GEOM_M6 = GeometriaStripline(w=83.51e-6, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6)
GEOM_FR4 = GeometriaStripline(w=54.79e-6, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6)


@pytest.mark.parametrize("eps_r", [1.0, 3.34, 3.45, 4.59])
def test_velocidad_de_fase_exacta(eps_r: float) -> None:
    """En stripline homogénea sin pérdidas, vp = c0 / sqrt(eps_r) para ambos modos."""
    res = resolver_seccion_2d(GEOM_M6, eps_r=eps_r, nivel_malla=3, calcular_factores_a=False)
    vp_esperada = C0 / np.sqrt(eps_r)
    assert abs(res.vp_dd - vp_esperada) / vp_esperada < 1e-12
    assert abs(res.vp_cc - vp_esperada) / vp_esperada < 1e-12


def test_solucion_analitica_cohn_1955() -> None:
    """Acuerdo < 0,20 % frente a las integrales elípticas exactas de Cohn (1955)."""
    w, s, h1, h2 = 150e-6, 150e-6, 100e-6, 100e-6
    t_delgada = 0.005e-6
    b = h1 + t_delgada + h2
    eps_r = 3.34

    z_dd_cohn, z_cc_cohn = solucion_cohn_delgada(w, s, b, eps_r=eps_r)
    geom = GeometriaStripline(w=w, s=s, t=t_delgada, h1=h1, h2=h2)
    res = resolver_seccion_2d(geom, eps_r=eps_r, nivel_malla=5, grading=2.8, calcular_factores_a=False)

    err_dd = abs(res.z_dd - z_dd_cohn) / z_dd_cohn
    err_cc = abs(res.z_cc - z_cc_cohn) / z_cc_cohn
    assert err_dd < 0.0020
    assert err_cc < 0.0020


def test_ajuste_ancho_100_ohm() -> None:
    """El ajuste de ancho alcanza 100 Ohm diferenciales con precisión."""
    w_fit = ajustar_ancho_diferencial(100.0, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6, eps_r=3.34, nivel_malla=3)
    geom = GeometriaStripline(w=w_fit, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6)
    res = resolver_seccion_2d(geom, eps_r=3.34, nivel_malla=3, calcular_factores_a=False)
    assert abs(res.z_dd - 100.0) < 1e-3


def test_ojo_estadistico_canal_ideal() -> None:
    """En canal ideal sin pérdidas ni ruido, EH debe igualar la excursión entre niveles (333,33 mV)."""
    f_id = np.arange(0.0, 425.0e9 + 1e6, 100e6)
    eh = ojo_estadistico_pam4(
        f_id,
        np.ones_like(f_id, dtype=complex),
        ffe_taps=(1.0,),
        ffe_cursor_idx=0,
        ctle_dc_db=0.0,
        sigma_ruido_mv=0.0,
        tr_ui=0.0,
        v_pp_mv=1000.0,
    )
    assert abs(eh - 1000.0 / 3.0) < 1.0


@pytest.mark.parametrize(
    ("laminado", "geom", "dk"),
    [("megtron6", GEOM_M6, 3.34), ("fr4", GEOM_FR4, 4.59)],
)
def test_convergencia_de_malla_niveles_1_a_5(laminado: str, geom: GeometriaStripline, dk: float) -> None:
    """Convergencia monótona de C_dd y cambio <= 0,025 dB y <= 0,2 mV en nivel 4->5."""
    f_hz = np.arange(0.0, 50.0e9 + 1e6, 10e6)
    idx_nyq = int(np.argmin(np.abs(f_hz - 26.5625e9)))
    c_odds, ils, ehs = [], [], []

    for lvl in range(1, 6):
        res = resolver_seccion_2d(geom, eps_r=dk, nivel_malla=lvl)
        lin = simular_linea_250mm(
            res, f_hz, laminado=laminado, modelo_dielectrico="djordjevic_1t", modelo_rugosidad="huray", rq_um=0.404
        )
        c_odds.append(res.c_odd_vac)
        ils.append(float(-20.0 * np.log10(np.abs(lin.sdd21[idx_nyq]))))
        ehs.append(ojo_estadistico_pam4(f_hz, lin.sdd21))

    # Cota variacional superior de Dirichlet: C_odd decrece monótonamente al refinar
    assert all(c_odds[k] > c_odds[k + 1] for k in range(len(c_odds) - 1))
    assert abs(ils[4] - ils[3]) < 0.025
    assert abs(ehs[4] - ehs[3]) < 0.2


def test_insensibilidad_frontera_lateral() -> None:
    """Diferencia entre d_lat = 5*H y d_lat = 8*H despreciable en Zdd (< 0,05 %) e IL (< 0,025 dB)."""
    h_tot = GEOM_M6.altura_total
    g5 = GeometriaStripline(w=GEOM_M6.w, s=GEOM_M6.s, t=GEOM_M6.t, h1=GEOM_M6.h1, h2=GEOM_M6.h2, d_lat=5.0 * h_tot)
    g8 = GeometriaStripline(w=GEOM_M6.w, s=GEOM_M6.s, t=GEOM_M6.t, h1=GEOM_M6.h1, h2=GEOM_M6.h2, d_lat=8.0 * h_tot)
    r5 = resolver_seccion_2d(g5, eps_r=3.34, nivel_malla=4)
    r8 = resolver_seccion_2d(g8, eps_r=3.34, nivel_malla=4)

    assert abs(r5.z_dd - r8.z_dd) / r8.z_dd < 5e-4
    f_hz = np.arange(0.0, 50.0e9 + 1e6, 50e6)
    l5 = simular_linea_250mm(r5, f_hz, laminado="megtron6", modelo_rugosidad="huray", rq_um=0.404)
    l8 = simular_linea_250mm(r8, f_hz, laminado="megtron6", modelo_rugosidad="huray", rq_um=0.404)
    diff_il_arr = np.abs(20.0 * np.log10(np.abs(l5.sdd21)) - 20.0 * np.log10(np.abs(l8.sdd21)))
    idx_nyq = int(np.argmin(np.abs(f_hz - 26.5625e9)))
    assert diff_il_arr[idx_nyq] < 0.015
    assert np.max(diff_il_arr) < 0.025


def test_consistencia_factores_a_variacional_vs_flujo() -> None:
    """Acuerdo en planos lisos (< 3,5 %) y convergencia monótona de A_dd en ambos métodos."""
    a_vars, a_flus = [], []
    for lvl in range(1, 6):
        res = resolver_seccion_2d(GEOM_M6, eps_r=3.34, nivel_malla=lvl)
        a_var = sum(res.factores_a_dd.values())
        a_flu = sum(res.factores_a_dd_flujo.values())
        a_vars.append(a_var)
        a_flus.append(a_flu)
        if lvl >= 4:
            for plano in ("gnd_top", "gnd_bot"):
                err_plano = abs(res.factores_a_dd[plano] - res.factores_a_dd_flujo[plano]) / res.factores_a_dd[plano]
                assert err_plano < 0.035
            assert abs(a_var - a_flu) / a_var < 0.07

    assert all(a_vars[k] < a_vars[k + 1] for k in range(len(a_vars) - 1))
    assert all(a_flus[k] < a_flus[k + 1] for k in range(len(a_flus) - 1))
    # El método variacional converge más rápido en el último paso
    paso_var = abs(a_vars[-1] - a_vars[-2]) / a_vars[-1]
    paso_flu = abs(a_flus[-1] - a_flus[-2]) / a_flus[-1]
    assert paso_var < paso_flu


def test_erd_fem_interpolado_exactitud() -> None:
    """El evaluador interpolado de 6 anclas reproduce el FEM ERD directo con error < 1e-8."""
    f_hz = np.linspace(0.0, 70.0e9, 701)
    eps_d = evaluar_dielectrico(f_hz, "megtron6", "djordjevic_1t")
    erd_dk = PERFILES_LAMINADO["megtron6"].erd_dk_mult * 3.34
    erd_df = PERFILES_LAMINADO["megtron6"].erd_df
    rq_um = 0.404

    c_dd_int, c_cc_int = capacitancia_compleja_erd_fem_interpolada(
        GEOM_M6, eps_d, rq_um=rq_um, erd_dk=erd_dk, erd_df=erd_df, nivel_malla=3
    )

    idx_eval = np.array([50, 200, 450, 620])
    tr_m = 2.0 * rq_a_rz_triangular(rq_um) * 1e-6
    eps_erd = erd_dk * (1.0 - 1j * erd_df)
    c_dd_dir, c_cc_dir = resolver_capacitancia_compleja_erd_fem(
        GEOM_M6, eps_d[idx_eval], np.full(len(idx_eval), eps_erd), tr_m, nivel_malla=3
    )

    assert np.max(np.abs(c_dd_int[idx_eval] - c_dd_dir) / np.abs(c_dd_dir)) < 1e-8
    assert np.max(np.abs(c_cc_int[idx_eval] - c_cc_dir) / np.abs(c_cc_dir)) < 1e-8


def test_pasividad_y_reciprocidad_24_configuraciones() -> None:
    """Todas las 24 combinaciones del factorial de forma (0-70 GHz, paso 10 MHz) son pasivas y recíprocas."""
    f_hz = np.arange(0.0, 70.0e9 + 1e6, 10e6)
    res_m6 = resolver_seccion_2d(GEOM_M6, eps_r=3.34, nivel_malla=4)
    res_fr4 = resolver_seccion_2d(GEOM_FR4, eps_r=4.59, nivel_malla=4)

    modelos_diel = ("djordjevic_1t", "djordjevic_2t", "tabulado")
    modelos_rug = ("hammerstad", "huray", "gradiente", "erd")

    for lam, res in (("megtron6", res_m6), ("fr4", res_fr4)):
        for m_diel in modelos_diel:
            for m_rug in modelos_rug:
                lin = simular_linea_250mm(
                    res, f_hz, laminado=lam, modelo_dielectrico=m_diel, modelo_rugosidad=m_rug, rq_um=0.404
                )
                assert lin.max_valor_singular <= 1.0 + 1e-12, f"Pasividad rota en {lam}/{m_diel}/{m_rug}"
                assert lin.max_asim_reciprocidad < 1e-14, f"Reciprocidad rota en {lam}/{m_diel}/{m_rug}"


def test_skew_conversion_modo_y_lector_touchstone(tmp_path: Path) -> None:
    """Verifica (2/w)*arcsin|Scd21| = skew_s (Wang 2020) y compatibilidad con verificar_lector.py."""
    f_hz = np.arange(0.0, 50.0e9 + 1e6, 10e6)
    # Línea casi sin pérdidas para aislar la fórmula analítica exacta de Wang (2020)
    res = resolver_seccion_2d(GEOM_M6, eps_r=3.34, nivel_malla=3)
    skew = 10.0e-12
    lin = simular_linea_250mm(
        res,
        f_hz,
        laminado="megtron6",
        modelo_dielectrico="djordjevic_1t",
        modelo_rugosidad="liso",
        rq_um=0.0,
        skew_s=skew,
        rel_df=-1.0,      # tan_d = 0
        sigma_cu=1e15,    # pérdidas de cobre ~ 0
    )
    assert lin.max_valor_singular <= 1.0 + 1e-12
    assert lin.max_asim_reciprocidad < 1e-14

    # En 1..25 GHz (w*skew < pi) la inversión de Wang (2020) debe dar 10 ps exactos
    mask = (f_hz >= 1.0e9) & (f_hz <= 25.0e9)
    w_m = 2.0 * np.pi * f_hz[mask]
    skew_est = (2.0 / w_m) * np.arcsin(np.abs(lin.scd21[mask]))
    assert np.max(np.abs(skew_est - skew)) < 5e-14

    # Exportar .s4p y verificar que verificar_lector.py lo lee con IL idéntica
    lin_real = simular_linea_250mm(
        res, f_hz, laminado="megtron6", modelo_dielectrico="djordjevic_1t", modelo_rugosidad="huray", rq_um=0.404
    )
    ruta_s4p = tmp_path / "prueba_250mm.s4p"
    exportar_s4p(ruta_s4p, f_hz, lin_real.s_4p)

    idx_nyq = int(np.argmin(np.abs(f_hz - 26.5625e9)))
    # verificar_lector.py interpola en exactamente 26.5625 GHz
    sdd21_nyq = np.interp(26.5625e9, f_hz, lin_real.sdd21.real) + 1j * np.interp(26.5625e9, f_hz, lin_real.sdd21.imag)
    il_esperada = -20.0 * np.log10(np.abs(sdd21_nyq))

    verificador = Path(__file__).resolve().parents[1] / "com" / "prueba" / "verificar_lector.py"
    proc = subprocess.run(
        [sys.executable, str(verificador), str(ruta_s4p)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert f"{il_esperada:.4f} dB" in proc.stdout
    _ = idx_nyq
