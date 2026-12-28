"""Pruebas de verificación de instrumentos de campaña (OE1–OE4)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import numpy as np
import pytest

from campana.causalidad_pasividad import (
    diagnosticar_s4p,
    imponer_causalidad_pasividad,
    verificar_causalidad,
    verificar_pasividad,
)
from campana.com_batch import DIR_COM_PRUEBA, evaluar_com_lote
from campana.sobol_sustituto import (
    ajustar_mejor_sustituto,
    estimar_sobol_saltelli,
    generar_muestras_lhs,
)
from campana.verificar_ltspice import ejecutar_verificacion_ltspice
from entorno import LTSPICE_EXE, OCTAVE_CLI
from solver2d import GeometriaStripline, PERFILES_LAMINADO, resolver_seccion_2d, simular_linea_250mm

RAIZ = Path(__file__).resolve().parents[2]


def test_causalidad_pasividad_y_violacion_inyectada() -> None:
    """Canal RLGC pasa diagnóstico; violación anticausal es detectada y corregida."""
    f_hz = np.arange(0.0, 70.0e9 + 1e6, 20.0e6)
    geom = GeometriaStripline(w=83.87658e-6, s=150.0e-6, t=18.0e-6, h1=100.0e-6, h2=100.0e-6)
    fem = resolver_seccion_2d(geom, eps_r=3.34, nivel_malla=3)
    m6 = PERFILES_LAMINADO["megtron6"]
    lin = simular_linea_250mm(fem, f_hz, laminado="megtron6", rq_um=m6.rq_nom_um)

    diag = diagnosticar_s4p(f_hz, lin.s_4p)
    assert diag.pasividad_ok
    assert diag.causalidad_ok

    # Inyectar eco anticausal en Sdd21 (+1.2 ns de adelanto -> energía antes de t=0) y no-pasividad
    s_malo = lin.s_4p.copy()
    eco_anti = 0.08 * np.exp(+1j * 2.0 * np.pi * f_hz * 1.2e-9)
    s_malo[:, 1, 0] += eco_anti
    s_malo[:, 0, 1] += eco_anti
    s_malo[:, 3, 2] += eco_anti
    s_malo[:, 2, 3] += eco_anti
    s_malo[:, 1, 2] -= eco_anti
    s_malo[:, 2, 1] -= eco_anti
    s_malo[:, 3, 0] -= eco_anti
    s_malo[:, 0, 3] -= eco_anti
    _, kk_malo, _, caus_malo = verificar_causalidad(f_hz, s_malo)
    assert not caus_malo
    assert kk_malo > 0.05

    s_corr = imponer_causalidad_pasividad(f_hz, s_malo)
    max_sv_corr, pas_corr = verificar_pasividad(s_corr)
    e_anti_corr, _, _, _ = verificar_causalidad(f_hz, s_corr)
    assert pas_corr and max_sv_corr <= 1.0 + 1e-10
    assert e_anti_corr < 1e-4


def test_sustituto_sobol_ishigami_analitico() -> None:
    """Recupera Q^2 > 0,95 y los 6 índices de Sobol analíticos de Ishigami (a=7, b=0,1)."""
    def ishigami(u: np.ndarray) -> np.ndarray:
        x = (2.0 * u - 1.0) * np.pi
        return np.sin(x[:, 0]) + 7.0 * (np.sin(x[:, 1]) ** 2) + 0.1 * (x[:, 2] ** 4) * np.sin(x[:, 0])

    u_tr = generar_muestras_lhs(200, 3, seed=2026)
    u_val = generar_muestras_lhs(50, 3, seed=2027)
    y_tr = ishigami(u_tr)
    y_val = ishigami(u_val)

    modelo, nom, q2, rmse = ajustar_mejor_sustituto(u_tr, y_tr, u_val, y_val, seed=2026)
    assert q2 > 0.95

    res = estimar_sobol_saltelli(
        modelo=modelo,
        transformar_fn=lambda x: x,
        nombres_variables=("x1", "x2", "x3"),
        nombre_metrica="ishigami",
        modelo_nombre=nom,
        q2_val=q2,
        rmse_val=rmse,
        n_train=200,
        n_val=50,
        n_base=16384,
        n_boot=200,
        seed=2026,
    )
    ref_s1 = {"x1": 0.3139, "x2": 0.4424, "x3": 0.0}
    ref_st = {"x1": 0.5576, "x2": 0.4424, "x3": 0.2437}
    for k in ("x1", "x2", "x3"):
        assert abs(res.s1[k] - ref_s1[k]) < 0.04
        assert abs(res.st[k] - ref_st[k]) < 0.04


@pytest.mark.skipif(not LTSPICE_EXE.exists(), reason="LTspice no disponible")
def test_verificacion_ltspice_canal_dispersivo(tmp_path) -> None:
    """Verifica el cruce Python vs LTspice 26.0 en respuesta al pulso Megtron 6 250 mm (< 1 %)."""
    res = ejecutar_verificacion_ltspice(tmp_path)
    assert res["nrmse_ltspice_vs_python_racional_pct"] < 1.0
    assert res["nrmse_ltspice_vs_python_directo_pct"] < 2.0


@pytest.mark.skipif(
    not OCTAVE_CLI.exists() or not (DIR_COM_PRUEBA / "com_ieee8023_93a_370.m").exists(),
    reason="requiere GNU Octave y el código COM 3.70 (no se redistribuye)",
)
def test_com_batch_octave_equivale_referencia() -> None:
    """El evaluador por lote paralelo de Octave reproduce COM caso 2 de m6_250mm_lvl4.s4p."""
    s4p_ref = RAIZ / "analisis" / "com" / "referencia" / "m6_250mm_lvl4.s4p"
    with tempfile.TemporaryDirectory() as tmp:
        cache_tmp = Path(tmp) / "cache.json"
        res = evaluar_com_lote([s4p_ref], cache_path=cache_tmp, n_workers=1)
        val = res[str(s4p_ref.resolve())]
        assert abs(val["com_db"] - 8.4846) < 1e-3
