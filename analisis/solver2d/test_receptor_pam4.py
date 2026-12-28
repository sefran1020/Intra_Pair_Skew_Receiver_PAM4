"""Pruebas unitarias y de convergencia para el receptor de referencia IEEE 802.3ck PAM-4."""

from __future__ import annotations

import time
import numpy as np
from scipy.special import erf

from solver2d import (
    ConfigReceptorPAM4,
    GeometriaStripline,
    PERFILES_LAMINADO,
    evaluar_receptor_referencia_pam4,
    ojo_estadistico_pam4,
    resolver_seccion_2d,
    simular_linea_250mm,
)
from solver2d.receptor_pam4 import _a_ni_desde_pdf

GEOM_M6 = GeometriaStripline(w=83.51e-6, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6)
GEOM_FR4 = GeometriaStripline(w=54.79e-6, s=150e-6, t=18e-6, h1=100e-6, h2=100e-6)


def test_perfiles_cobre_trazables() -> None:
    """Los perfiles nominales incluyen tolerancias de rugosidad del fabricante (18 um, 1/2 oz)."""
    m6 = PERFILES_LAMINADO["megtron6"]
    fr4 = PERFILES_LAMINADO["fr4"]
    assert np.isclose(m6.rz_nom_um, 1.40)
    assert np.isclose(m6.rz_min_um, 1.04) and np.isclose(m6.rz_max_um, 1.81)
    assert np.isclose(m6.rq_nom_um, 1.40 / (2.0 * np.sqrt(3.0)), rtol=1e-6)

    assert np.isclose(fr4.rz_nom_um, 3.60)
    assert np.isclose(fr4.rz_min_um, 2.50) and np.isclose(fr4.rz_max_um, 5.00)
    assert np.isclose(fr4.rq_nom_um, 3.60 / (2.0 * np.sqrt(3.0)), rtol=1e-6)


def test_receptor_canal_ideal_cerrado() -> None:
    """En canal ideal sin ruido ni filtros, el receptor debe devolver 333,33 mV exactos."""
    f = np.arange(0.0, 100.0e9 + 1e6, 100.0e6)
    s21 = np.ones_like(f, dtype=complex)
    cfg = ConfigReceptorPAM4(
        a_v=0.5,
        r_lm=1.0,
        t_r_s=0.0,
        usar_butterworth=False,
        usar_ctle=False,
        usar_tx_ffe=False,
        usar_dfe=False,
        eta_0=0.0,
        snr_tx_db=np.inf,
        sigma_rj_ui=0.0,
        a_dd_ui=0.0,
    )
    res = evaluar_receptor_referencia_pam4(f, s21, cfg=cfg)
    assert abs(res.eh_mv - 1000.0 / 3.0) < 0.05


def test_receptor_invarianza_retardo_puro() -> None:
    """Un retardo puro de 1,5 ns mantiene idéntica la altura de ojo EH (< 0,05 mV)."""
    f = np.arange(0.0, 70.0e9 + 1e6, 50.0e6)
    tau = 1.5e-9
    s21_0 = np.ones_like(f, dtype=complex)
    s21_d = np.exp(-1j * 2.0 * np.pi * f * tau)

    r0 = evaluar_receptor_referencia_pam4(f, s21_0)
    rd = evaluar_receptor_referencia_pam4(f, s21_d)
    assert abs(rd.eh_mv - r0.eh_mv) < 0.05
    esperado_shift = int(round(tau * 32 * 53.125e9))
    assert abs((rd.cursor_idx - r0.cursor_idx) - esperado_shift) <= 2


def test_receptor_pulso_gaussiano_analitico() -> None:
    """Verifica el canal gaussiano cerrado frente a sumatoria exacta (< 0,05 mV) y erf continua (< 0,5 mV)."""
    sigma_t = 12e-12
    for m_sps, tol_erf in [(32, 2.5), (128, 0.5)]:
        cfg = ConfigReceptorPAM4(
            a_v=0.5,
            r_lm=1.0,
            t_r_s=0.0,
            usar_butterworth=False,
            usar_ctle=False,
            usar_tx_ffe=False,
            usar_dfe=False,
            eta_0=0.0,
            snr_tx_db=np.inf,
            sigma_rj_ui=0.0,
            a_dd_ui=0.0,
            m_sps=m_sps,
            der0=1e-4,
        )
        df = 50.0e6
        f_nyq = 0.5 * m_sps * cfg.fb_hz
        f = np.arange(0.0, f_nyq + 0.5 * df, df)
        s21 = np.exp(-0.5 * (2.0 * np.pi * f * sigma_t) ** 2)
        res = evaluar_receptor_referencia_pam4(f, s21, cfg=cfg)

        t_ui = 1.0 / cfg.fb_hz
        dt = t_ui / m_sps
        t_c = (res.cursor_idx - 45 * m_sps) * dt
        k_vec = np.arange(-25, 81)
        t_grid = t_c + k_vec * t_ui
        k_pulse = np.arange(m_sps) * dt
        dt_mat = t_grid[:, None] - k_pulse[None, :]
        h_sum = 0.5 * np.sum(
            dt / (np.sqrt(2.0 * np.pi) * sigma_t) * np.exp(-0.5 * (dt_mat / sigma_t) ** 2),
            axis=1,
        )
        p0 = int(np.argmax(h_sum))
        cur_s = float(h_sum[p0])
        ani_s = _a_ni_desde_pdf(np.delete(h_sum, p0), np.array([]), 0.0, 4, 1e-4, cur_s / 3.0)
        assert abs(res.eh_mv - 2000.0 * (cur_s / 3.0 - ani_s)) < 0.05

        if m_sps == 128:
            t_m = t_c + 0.5 * dt + k_vec * t_ui
            h_erf = 0.25 * (
                erf(t_m / (np.sqrt(2.0) * sigma_t))
                - erf((t_m - t_ui) / (np.sqrt(2.0) * sigma_t))
            )
            p0e = int(np.argmax(h_erf))
            cur_e = float(h_erf[p0e])
            ani_e = _a_ni_desde_pdf(np.delete(h_erf, p0e), np.array([]), 0.0, 4, 1e-4, cur_e / 3.0)
            assert abs(res.eh_mv - 2000.0 * (cur_e / 3.0 - ani_e)) < tol_erf


def test_invarianza_sobremuestreo_y_restricciones() -> None:
    """Verifica tiempo < 2,5 s, restricciones 802.3ck y convergencia con sobremuestreo (<= 0,2 mV)."""
    m6 = PERFILES_LAMINADO["megtron6"]
    f_hz = np.arange(0.0, 70.0e9 + 1e6, 50.0e6)
    fem = resolver_seccion_2d(GEOM_M6, eps_r=3.34, nivel_malla=4)
    lin = simular_linea_250mm(fem, f_hz, laminado="megtron6", rq_um=m6.rq_nom_um)

    t0 = time.perf_counter()
    r32 = evaluar_receptor_referencia_pam4(f_hz, lin.sdd21, ConfigReceptorPAM4(m_sps=32))
    elapsed = time.perf_counter() - t0

    assert elapsed < 2.5, f"Evaluación demasiado lenta: {elapsed:.3f} s"
    assert r32.tx_ffe[3] >= 0.54 - 1e-9
    assert len(r32.dfe_taps) == 12
    assert -20.0 <= r32.g_dc_db <= 0.0
    assert -6.0 <= r32.g_dc_hp_db <= 0.0
    assert abs(ojo_estadistico_pam4(f_hz, lin.sdd21) - r32.eh_mv) < 1e-9

    # Verificar convergencia de sobremuestreo (M=32 vs M=128) al punto óptimo de FOM
    cm3, cm2, cm1, _c0, cp1 = r32.tx_ffe
    r64_fix = evaluar_receptor_referencia_pam4(
        f_hz,
        lin.sdd21,
        ConfigReceptorPAM4(
            m_sps=64,
            g_dc_db_vals=(r32.g_dc_db,),
            g_dc_hp_db_vals=(r32.g_dc_hp_db,),
            cm3_vals=(cm3,),
            cm2_vals=(cm2,),
            cm1_vals=(cm1,),
            cp1_vals=(cp1,),
        ),
    )
    r128_fix = evaluar_receptor_referencia_pam4(
        f_hz,
        lin.sdd21,
        ConfigReceptorPAM4(
            m_sps=128,
            g_dc_db_vals=(r32.g_dc_db,),
            g_dc_hp_db_vals=(r32.g_dc_hp_db,),
            cm3_vals=(cm3,),
            cm2_vals=(cm2,),
            cm1_vals=(cm1,),
            cp1_vals=(cp1,),
        ),
    )
    assert abs(r32.eh_mv - r128_fix.eh_mv) <= 0.2
    assert abs(r64_fix.eh_mv - r128_fix.eh_mv) <= 0.2


def test_convergencia_malla_m6_y_fr4_con_receptor_referencia() -> None:
    """Verifica |Delta EH(4->5)| <= 0,2 mV con receptor 802.3ck en Megtron 6 y FR-4."""
    f_hz = np.arange(0.0, 70.0e9 + 1e6, 50.0e6)

    m6 = PERFILES_LAMINADO["megtron6"]
    fem_m6_4 = resolver_seccion_2d(GEOM_M6, eps_r=3.34, nivel_malla=4)
    fem_m6_5 = resolver_seccion_2d(GEOM_M6, eps_r=3.34, nivel_malla=5)
    lin_m6_4 = simular_linea_250mm(fem_m6_4, f_hz, laminado="megtron6", rq_um=m6.rq_nom_um)
    lin_m6_5 = simular_linea_250mm(fem_m6_5, f_hz, laminado="megtron6", rq_um=m6.rq_nom_um)
    eh_m6_4 = ojo_estadistico_pam4(f_hz, lin_m6_4.sdd21)
    eh_m6_5 = ojo_estadistico_pam4(f_hz, lin_m6_5.sdd21)
    assert abs(eh_m6_5 - eh_m6_4) <= 0.2
    assert eh_m6_5 > 0.0

    fr4 = PERFILES_LAMINADO["fr4"]
    fem_fr4_4 = resolver_seccion_2d(GEOM_FR4, eps_r=4.59, nivel_malla=4)
    fem_fr4_5 = resolver_seccion_2d(GEOM_FR4, eps_r=4.59, nivel_malla=5)
    lin_fr4_4 = simular_linea_250mm(fem_fr4_4, f_hz, laminado="fr4", rq_um=fr4.rq_nom_um)
    lin_fr4_5 = simular_linea_250mm(fem_fr4_5, f_hz, laminado="fr4", rq_um=fr4.rq_nom_um)
    eh_fr4_4 = ojo_estadistico_pam4(f_hz, lin_fr4_4.sdd21)
    eh_fr4_5 = ojo_estadistico_pam4(f_hz, lin_fr4_5.sdd21)
    assert abs(eh_fr4_5 - eh_fr4_4) <= 0.2
