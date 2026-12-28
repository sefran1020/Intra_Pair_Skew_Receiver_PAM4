"""Driver COM/VBA para celda 3D de stripline diferencial en CST Studio Suite 2026 LE."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import shutil
import time
import numpy as np

from entorno import CST_WORK_DIR as SCRATCH_CST, abrir_cst
from solver2d.fem2d import C0, MU0
from solver2d.linea import _s_2puertos_uniforme
from solver2d.materiales import (
    PERFILES_LAMINADO,
    SIGMA_CU,
    evaluar_dielectrico,
    evaluar_impedancia_superficial,
    rq_a_rz_triangular,
)

LIMITE_CELDAS_LE = 20_000


@dataclass(frozen=True)
class ResultadoCSTCelda:
    """Resumen de una corrida 3D simétrica (odd + even) en CST 2026."""

    etiqueta: str
    laminado: str
    w_um: float
    l_cell_mm: float
    steps_per_box: int
    modelo_dielectrico: str
    modelo_rugosidad: str
    rq_um: float
    n_tet_odd: int
    n_tet_even: int
    version_cst: str
    tiempo_s: float
    z_dd_05ghz: float
    z_cc_05ghz: float
    f_ghz_cst: np.ndarray
    s11_dd_cell: np.ndarray
    s21_dd_cell: np.ndarray
    s11_cc_cell: np.ndarray
    s21_cc_cell: np.ndarray
    dir_archivo: str


def _vba_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def leer_touchstone_s2p(ruta: Path) -> tuple[np.ndarray, np.ndarray]:
    """Lee un archivo Touchstone 1.0 de 2 puertos y devuelve (f_hz, s_2p [N, 2, 2])."""
    escala = 1.0
    fmt = "RI"
    z0 = 50.0
    tokens: list[str] = []

    for lin in ruta.read_text(encoding="ascii", errors="ignore").splitlines():
        lin = lin.split("!", 1)[0].strip()
        if not lin:
            continue
        if lin.startswith("#"):
            partes = lin[1:].upper().split()
            for idx, p in enumerate(partes):
                if p == "HZ":
                    escala = 1.0
                elif p == "KHZ":
                    escala = 1e3
                elif p == "MHZ":
                    escala = 1e6
                elif p == "GHZ":
                    escala = 1e9
                elif p in ("RI", "MA", "DB"):
                    fmt = p
                elif p == "R" and idx + 1 < len(partes):
                    z0 = float(partes[idx + 1])
            continue
        tokens.extend(lin.split())

    _ = z0
    vals = np.array(tokens, dtype=float)
    if vals.size % 9 != 0:
        raise ValueError(f"Touchstone .s2p inválido en {ruta}: {vals.size} tokens.")
    mat = vals.reshape(-1, 9)
    f_hz = mat[:, 0] * escala
    pares = mat[:, 1:].reshape(-1, 4, 2)

    if fmt == "RI":
        c = pares[:, :, 0] + 1j * pares[:, :, 1]
    elif fmt == "MA":
        ang = np.deg2rad(pares[:, :, 1])
        c = pares[:, :, 0] * np.exp(1j * ang)
    else:  # DB
        mag = 10.0 ** (pares[:, :, 0] / 20.0)
        ang = np.deg2rad(pares[:, :, 1])
        c = mag * np.exp(1j * ang)

    # Touchstone .s2p ordena: S11, S21, S12, S22
    s = np.empty((len(f_hz), 2, 2), dtype=complex)
    s[:, 0, 0] = c[:, 0]
    s[:, 1, 0] = c[:, 1]
    s[:, 0, 1] = c[:, 2]
    s[:, 1, 1] = c[:, 3]
    return f_hz, s


def _vba_dielectrico(laminado: str, modelo_dielectrico: str, f_min_ghz: float, f_max_ghz: float) -> str:
    perfil = PERFILES_LAMINADO[laminado]
    if modelo_dielectrico == "constante":
        return f'''
With Material
    .Reset
    .Name "SUBSTRATE"
    .FrqType "hf"
    .Type "Normal"
    .SetMaterialUnit "GHz", "mm"
    .Epsilon "{perfil.dk_ancla}"
    .Mu "1.0"
    .Kappa "0.0"
    .TanD "{perfil.df_ancla}"
    .TanDFreq "{perfil.f_ancla_ghz}"
    .TanDGiven "True"
    .TanDModel "ConstTanD"
    .DispModelEps "None"
    .DispModelMu "None"
    .Colour "0.45", "0.75", "0.25"
    .Transparency "30"
    .Create
End With
'''

    f_s_ghz = np.geomspace(max(0.2, f_min_ghz), max(f_max_ghz, 75.0), 25)
    eps_c = evaluar_dielectrico(f_s_ghz * 1e9, laminado=perfil, modelo=modelo_dielectrico)
    filas = []
    for fg, ec in zip(f_s_ghz, eps_c):
        eps_re = float(np.real(ec))
        eps_im = max(float(-np.imag(ec)), 1e-8)
        filas.append(f'    .AddDispersionFittingValueEps "{fg:.8g}", "{eps_re:.10g}", "{eps_im:.10g}", "1.0"')
    tabla = "\n".join(filas)
    return f'''
With Material
    .Reset
    .Name "SUBSTRATE"
    .FrqType "all"
    .Type "Normal"
    .SetMaterialUnit "GHz", "mm"
    .Epsilon "{float(np.real(eps_c[0])):.10g}"
    .Mu "1.0"
    .Kappa "0.0"
    .TanD "0.0"
    .TanDFreq "0.0"
    .TanDGiven "False"
    .TanDModel "ConstTanD"
    .DispModelEps "None"
    .DispModelMu "None"
    .DispersiveFittingSchemeEps "Nth Order"
    .MaximalOrderNthModelFitEps "10"
    .ErrorLimitNthModelFitEps "0.002"
    .UseOnlyDataInSimFreqRangeNthModelEps "False"
    .DispersiveFittingFormatEps "Real_Imag"
{tabla}
    .UseGeneralDispersionEps "True"
    .UseGeneralDispersionMu "False"
    .Colour "0.45", "0.75", "0.25"
    .Transparency "30"
    .Create
End With
'''


def _vba_cobre(modelo_rugosidad: str, rq_um: float, f_min_ghz: float, f_max_ghz: float, laminado: str) -> str:
    extra = ""
    if modelo_rugosidad == "erd":
        perfil = PERFILES_LAMINADO[laminado]
        eps_erd_re = perfil.erd_dk_mult * perfil.dk_ancla
        eps_erd_im = eps_erd_re * perfil.erd_df
        extra = f'''
With Material
    .Reset
    .Name "ERD_MAT"
    .FrqType "hf"
    .Type "Normal"
    .SetMaterialUnit "GHz", "mm"
    .Epsilon "{eps_erd_re:.8g}"
    .Mu "1.0"
    .Kappa "0.0"
    .TanD "{perfil.erd_df:.8g}"
    .TanDFreq "{perfil.f_ancla_ghz:.8g}"
    .TanDGiven "True"
    .TanDModel "ConstTanD"
    .Colour "0.85", "0.25", "0.25"
    .Transparency "40"
    .Create
End With
'''

    if modelo_rugosidad in ("liso", "erd"):
        cobre = '''
With Material
    .Reset
    .Name "COPPER"
    .FrqType "all"
    .Type "Lossy metal"
    .SetMaterialUnit "GHz", "mm"
    .Mu "1.0"
    .Kappa "5.8e7"
    .LossyMetalSIRoughness "0.0"
    .Colour "1.0", "0.55", "0.10"
    .Create
End With
'''
        return cobre + extra

    if modelo_rugosidad == "gradiente_nativo":
        # Roughness RMS en unidades de geometría (mm)
        rq_mm = rq_um * 1e-3
        return f'''
With Material
    .Reset
    .Name "COPPER"
    .FrqType "all"
    .Type "Lossy metal"
    .SetMaterialUnit "GHz", "mm"
    .Mu "1.0"
    .Kappa "5.8e7"
    .LossyMetalSIRoughness "{rq_mm:.10g}"
    .Colour "1.0", "0.55", "0.10"
    .Create
End With
'''

    # Modelos con impedancia superficial tabulada Z_s(f) = R_s(f) + j X_s(f)
    f_ghz = np.geomspace(max(0.05, f_min_ghz * 0.2), max(120.0, f_max_ghz * 1.5), 91)
    zs = evaluar_impedancia_superficial(f_ghz * 1e9, modelo_rugosidad=modelo_rugosidad, rq_um=rq_um, sigma=SIGMA_CU)
    filas = []
    for fg, zval in zip(f_ghz, zs):
        rs = max(float(np.real(zval)), 1e-9)
        xs = max(float(np.imag(zval)), 1e-9)
        filas.append(f'    .AddTabulatedSurfaceImpedanceFittingValue "{fg:.10g}", "{rs:.12g}", "{xs:.12g}", "1"')
    tabla = "\n".join(filas)
    return f'''
With Material
    .Reset
    .Name "COPPER"
    .FrqType "All"
    .SetMaterialUnit "GHz", "mm"
    .Type "Lossy Metal"
    .SetTabulatedSurfaceImpedanceModel "Opaque"
{tabla}
    .ErrorLimitNthModelFitTabSI "0.005"
    .Create
End With
'''


def _vba_geometria_halfcell(
    l_cell_mm: float,
    w_um: float,
    s_um: float,
    t_um: float,
    h1_um: float,
    h2_um: float,
    incluir_erd: bool = False,
    tr_um: float = 0.0,
) -> str:
    w_mm = w_um * 1e-3
    s_mm = s_um * 1e-3
    t_mm = t_um * 1e-3
    h1_mm = h1_um * 1e-3
    h2_mm = h2_um * 1e-3
    h_tot = h1_mm + t_mm + h2_mm
    d_lat = 5.0 * h_tot
    y_max = 0.5 * s_mm + w_mm + d_lat
    y1 = 0.5 * s_mm
    y2 = y1 + w_mm
    z_tr_top = h1_mm + t_mm
    z_sub_top = h_tot
    z_gnd_top = z_sub_top + t_mm

    erd_vba = ""
    if incluir_erd and tr_um > 0.0:
        tr_mm = tr_um * 1e-3
        erd_vba = f'''
With Brick
    .Reset
    .Name "erd_bot_gnd"
    .Component "cell"
    .Material "ERD_MAT"
    .Xrange "0", "{l_cell_mm:.8g}"
    .Yrange "0", "{y_max:.8g}"
    .Zrange "0", "{tr_mm:.8g}"
    .Create
End With
With Solid
    .Insert "cell:substrate", "cell:erd_bot_gnd"
End With
With Brick
    .Reset
    .Name "erd_top_gnd"
    .Component "cell"
    .Material "ERD_MAT"
    .Xrange "0", "{l_cell_mm:.8g}"
    .Yrange "0", "{y_max:.8g}"
    .Zrange "{z_sub_top - tr_mm:.8g}", "{z_sub_top:.8g}"
    .Create
End With
With Solid
    .Insert "cell:substrate", "cell:erd_top_gnd"
End With
With Brick
    .Reset
    .Name "erd_sig_bot"
    .Component "cell"
    .Material "ERD_MAT"
    .Xrange "0", "{l_cell_mm:.8g}"
    .Yrange "{y1:.8g}", "{y2:.8g}"
    .Zrange "{h1_mm - tr_mm:.8g}", "{h1_mm:.8g}"
    .Create
End With
With Solid
    .Insert "cell:substrate", "cell:erd_sig_bot"
End With
With Brick
    .Reset
    .Name "erd_sig_top"
    .Component "cell"
    .Material "ERD_MAT"
    .Xrange "0", "{l_cell_mm:.8g}"
    .Yrange "{y1:.8g}", "{y2:.8g}"
    .Zrange "{z_tr_top:.8g}", "{z_tr_top + tr_mm:.8g}"
    .Create
End With
With Solid
    .Insert "cell:substrate", "cell:erd_sig_top"
End With
'''

    return f'''
With Component
    .New "cell"
End With

With Brick
    .Reset
    .Name "substrate"
    .Component "cell"
    .Material "SUBSTRATE"
    .Xrange "0", "{l_cell_mm:.8g}"
    .Yrange "0", "{y_max:.8g}"
    .Zrange "0", "{z_sub_top:.8g}"
    .Create
End With

With Brick
    .Reset
    .Name "gnd_bot"
    .Component "cell"
    .Material "COPPER"
    .Xrange "0", "{l_cell_mm:.8g}"
    .Yrange "0", "{y_max:.8g}"
    .Zrange "{-t_mm:.8g}", "0"
    .Create
End With

With Brick
    .Reset
    .Name "signal"
    .Component "cell"
    .Material "COPPER"
    .Xrange "0", "{l_cell_mm:.8g}"
    .Yrange "{y1:.8g}", "{y2:.8g}"
    .Zrange "{h1_mm:.8g}", "{z_tr_top:.8g}"
    .Create
End With

With Solid
    .Insert "cell:substrate", "cell:signal"
End With

With Brick
    .Reset
    .Name "gnd_top"
    .Component "cell"
    .Material "COPPER"
    .Xrange "0", "{l_cell_mm:.8g}"
    .Yrange "0", "{y_max:.8g}"
    .Zrange "{z_sub_top:.8g}", "{z_gnd_top:.8g}"
    .Create
End With
{erd_vba}
With Port
    .Reset
    .PortNumber "1"
    .Label "P1"
    .NumberOfModes "1"
    .AdjustPolarization False
    .PolarizationAngle "0.0"
    .ReferencePlaneDistance "0.0"
    .TextSize "40"
    .Coordinates "Full"
    .Orientation "xmin"
    .PortOnBound "True"
    .ClipPickedPortToBound "False"
    .Xrange "0", "0"
    .Yrange "0", "{y_max:.8g}"
    .Zrange "{-t_mm:.8g}", "{z_gnd_top:.8g}"
    .XrangeAdd "0.0", "0.0"
    .YrangeAdd "0.0", "0.0"
    .ZrangeAdd "0.0", "0.0"
    .SingleEnded "False"
    .Create
End With

With Port
    .Reset
    .PortNumber "2"
    .Label "P2"
    .NumberOfModes "1"
    .AdjustPolarization False
    .PolarizationAngle "0.0"
    .ReferencePlaneDistance "0.0"
    .TextSize "40"
    .Coordinates "Full"
    .Orientation "xmax"
    .PortOnBound "True"
    .ClipPickedPortToBound "False"
    .Xrange "{l_cell_mm:.8g}", "{l_cell_mm:.8g}"
    .Yrange "0", "{y_max:.8g}"
    .Zrange "{-t_mm:.8g}", "{z_gnd_top:.8g}"
    .XrangeAdd "0.0", "0.0"
    .YrangeAdd "0.0", "0.0"
    .ZrangeAdd "0.0", "0.0"
    .SingleEnded "False"
    .Create
End With
'''


def _vba_solver_malla(steps: int, ymin_bc: str, f_min_ghz: float, f_max_ghz: float) -> str:
    tet_wave = max(4, round(steps / 8) + 2)
    return f'''
With Units
    .Geometry "mm"
    .Frequency "GHz"
    .Time "ns"
End With

With Background
    .Reset
    .Type "Normal"
    .Epsilon "1.0"
    .Mu "1.0"
    .XminSpace "0.0"
    .XmaxSpace "0.0"
    .YminSpace "0.0"
    .YmaxSpace "0.0"
    .ZminSpace "0.0"
    .ZmaxSpace "0.0"
    .ApplyInAllDirections "False"
End With

With Boundary
    .Xmin "open"
    .Xmax "open"
    .Ymin "{ymin_bc}"
    .Ymax "electric"
    .Zmin "electric"
    .Zmax "electric"
    .Xsymmetry "none"
    .Ysymmetry "none"
    .Zsymmetry "none"
End With

With Solver
    .FrequencyRange "{f_min_ghz:.6g}", "{f_max_ghz:.6g}"
End With

With Mesh
    .MeshType "Tetrahedral"
    .SetCreator "High Frequency"
End With

With MeshSettings
    .SetMeshType "Tet"
    .Set "Version", 1
    .Set "StepsPerWaveNear", "{tet_wave}"
    .Set "StepsPerWaveFar", "{tet_wave}"
    .Set "PhaseErrorNear", "0.02"
    .Set "PhaseErrorFar", "0.02"
    .Set "CellsPerWavelengthPolicy", "automatic"
    .Set "StepsPerBoxNear", "{steps}"
    .Set "StepsPerBoxFar", "{max(4, steps // 4)}"
    .Set "ModelBoxDescrNear", "maxedge"
    .Set "ModelBoxDescrFar", "maxedge"
    .Set "UseRatioLimit", "0"
    .Set "RatioLimit", "100"
    .Set "MinStep", "0"
    .SetMeshType "Unstr"
    .Set "Method", "0"
End With

With MeshSettings
    .SetMeshType "Tet"
    .Set "CurvatureOrder", "1"
    .Set "CurvatureOrderPolicy", "automatic"
    .Set "CurvRefinementControl", "NormalTolerance"
    .Set "NormalTolerance", "22.5"
    .Set "SrfMeshGradation", "1.5"
    .Set "SrfMeshOptimization", "1"
    .Set "UseSameSrfAndVolMeshGradation", "1"
    .Set "VolMeshGradation", "1.5"
    .Set "VolMeshOptimization", "1"
End With

With MeshSettings
    .SetMeshType "Unstr"
    .Set "SmallFeatureSize", "0"
    .Set "CoincidenceTolerance", "1e-6"
    .Set "SelfIntersectionCheck", "1"
    .Set "OptimizeForPlanarStructures", "1"
End With

With FDSolver
    .Reset
    .SetMethod "Tetrahedral", "General purpose"
    .OrderTet "Second"
    .Stimulation "All", "All"
    .ResetExcitationList
    .ConsiderPortLossesTet "True"
    .AutoNormImpedance "False"
    .NormingImpedance "50"
    .ModesOnly "False"
    .AccuracyTet "1e-4"
    .LimitIterations "False"
    .StoreAllResults "False"
    .StoreResultsInCache "False"
    .Type "Auto"
    .MeshAdaptionTet "False"
    .AcceleratedRestart "True"
    .SParameterSweep "True"
    .UseDoublePrecision "True"
    .ExtrudeOpenBC "False"
    .SweepErrorThreshold "True", "0.001"
    .SweepErrorChecks "2"
    .SweepMinimumSamples "3"
    .SweepConsiderAll "True"
    .SetNumberOfResultDataSamples "1401"
    .SetResultDataSamplingMode "Automatic"
    .AddSampleInterval "", "", "1", "Automatic", "True"
    .AddSampleInterval "{f_min_ghz:.6g}", "{f_max_ghz:.6g}", "101", "Automatic", "False"
End With

With Solver
    .AdaptivePortMeshing "False"
End With

ChangeSolverType "HF Frequency Domain"
'''


def _correr_modo_cst(
    tag_limpio: str,
    modo: str,
    laminado: str,
    w_um: float,
    s_um: float,
    t_um: float,
    h1_um: float,
    h2_um: float,
    l_cell_mm: float,
    steps: int,
    modelo_dielectrico: str,
    modelo_rugosidad: str,
    rq_um: float,
    f_min_ghz: float,
    f_max_ghz: float,
    incluir_erd: bool,
    cst_app: object | None = None,
) -> tuple[int, str, np.ndarray, np.ndarray, Path, Path]:
    """Ejecuta una sola polaridad ('odd' o 'even') en ruta corta y retorna (n_tet, version, f_hz, s2p, cst_src, s2p_src)."""
    ymin_bc = "electric" if modo == "odd" else "magnetic"
    work_dir = SCRATCH_CST / f"{tag_limpio}_{modo}"
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    cst_path = work_dir / "celda.cst"
    s2p_stem = work_dir / "celda_z50"
    s2p_path = s2p_stem.with_suffix(".s2p")

    tr_um = 2.0 * rq_a_rz_triangular(rq_um) if incluir_erd else 0.0

    app_propia = cst_app is None
    app = abrir_cst() if app_propia else cst_app
    app.SetQuietMode(True)
    try:
        mws = app.NewMWS()
        version = str(mws.GetApplicationVersion())
        bloques = [
            ("Python: solver y malla", _vba_solver_malla(steps, ymin_bc, f_min_ghz, f_max_ghz)),
            ("Python: materiales", _vba_dielectrico(laminado, modelo_dielectrico, f_min_ghz, f_max_ghz) + _vba_cobre(modelo_rugosidad, rq_um, f_min_ghz, f_max_ghz, laminado)),
            ("Python: geometria half-cell", _vba_geometria_halfcell(l_cell_mm, w_um, s_um, t_um, h1_um, h2_um, incluir_erd=incluir_erd, tr_um=tr_um)),
        ]
        for titulo, vba in bloques:
            ok = mws.AddToHistory(titulo, vba)
            if ok is False:
                raise RuntimeError(f"CST rechazó etapa VBA: {titulo}")
        if not mws.Rebuild():
            raise RuntimeError(f"CST Rebuild falló en {tag_limpio}_{modo}")

        mws.SaveAs(str(cst_path), False)
        mesh = mws.Mesh()
        mesh.Update()
        pre_tet = int(mesh.GetNumberOfMeshCells())
        if pre_tet >= LIMITE_CELDAS_LE:
            raise ValueError(f"Malla CST pre-solve ({pre_tet}) >= {LIMITE_CELDAS_LE} en {tag_limpio}_{modo}")

        rc = int(mws.RunSolver())
        if rc not in (0, 1):
            raise RuntimeError(f"CST RunSolver devolvió {rc} en {tag_limpio}_{modo}")

        n_tet = int(mws.Mesh().GetNumberOfMeshCells())
        if n_tet <= 0 or n_tet >= LIMITE_CELDAS_LE:
            raise ValueError(f"Malla CST final fuera de límite ({n_tet}) en {tag_limpio}_{modo}")

        ts_vba = f'''
With Touchstone
    .Reset
    .FileName "{_vba_path(s2p_stem)}"
    .Impedance "50.0"
    .Write
End With
'''
        ok_ts = mws.AddToHistoryNoModelChange("Python: exportar touchstone", ts_vba)
        if ok_ts is False or not s2p_path.exists():
            raise RuntimeError(f"CST Touchstone no generó {s2p_path}")
        mws.Save()
        f_hz, s2p = leer_touchstone_s2p(s2p_path)
        return n_tet, version, f_hz, s2p, cst_path, s2p_path
    finally:
        if app_propia:
            try:
                app.Quit()
            except Exception:
                pass
            del app
            gc.collect()
            time.sleep(2.5)
        else:
            try:
                app.CloseProject()
            except Exception:
                pass


def extraer_parametros_modales_celda(
    f_hz: np.ndarray,
    s2p: np.ndarray,
    l_cell_m: float,
    z0_port: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extrae (gamma(f), Zc(f)) en [0.5 GHz .. f_max] sin ambigüedad de salto 2pi."""
    s11 = 0.5 * (s2p[:, 0, 0] + s2p[:, 1, 1])
    s21 = 0.5 * (s2p[:, 1, 0] + s2p[:, 0, 1])

    a = ((1.0 + s11) * (1.0 - s11) + s21**2) / (2.0 * s21)
    b = z0_port * ((1.0 + s11) ** 2 - s21**2) / (2.0 * s21)
    c = (1.0 / z0_port) * ((1.0 - s11) ** 2 - s21**2) / (2.0 * s21)

    zc = np.sqrt(b / c)
    # Orientar signo de sqrt para asegurar Re(Zc) > 0
    zc = np.where(zc.real < 0.0, -zc, zc)

    # Factor de propagación directo sin arccos:
    # A + B/Zc = cosh(g*L) + sinh(g*L) = exp(+g*L) -> exp(-g*L) = 1 / (A + B/Zc)
    exp_mg = 1.0 / (a + b / zc)
    alpha = -np.log(np.maximum(np.abs(exp_mg), 1e-15)) / l_cell_m
    alpha = np.maximum(alpha, 0.0)
    # Fase de transmisión: en celda de 1 mm, f <= 70 GHz => beta*L ~ 2.7 rad < pi (un solo lóbulo), más unwrap por seguridad
    phase = np.unwrap(np.angle(exp_mg))
    # Asegurar que el inicio a 0.5 GHz quede en el cuadrante negativo correcto (~ -0.02 rad)
    while phase[0] > 0.0:
        phase -= 2.0 * np.pi
    beta = -phase / l_cell_m
    gamma = alpha + 1j * beta
    return gamma, zc


def extender_celda_a_4puertos(
    res: ResultadoCSTCelda,
    f_objetivo_hz: np.ndarray,
    longitud_m: float = 0.250,
    s_um: float = 150.0,
    t_um: float = 18.0,
    h1_um: float = 100.0,
    h2_um: float = 100.0,
    z0: float = 50.0,
    sigma_cu: float = SIGMA_CU,
) -> tuple[np.ndarray, dict[str, float]]:
    """Interpola (gamma, Zc) de la celda CST desde DC a f_objetivo_hz y construye S4p a L metros."""
    l_cell_m = res.l_cell_mm * 1e-3
    f_cst = res.f_ghz_cst * 1e9

    s_dd_c = np.empty((len(f_cst), 2, 2), dtype=complex)
    s_dd_c[:, 0, 0] = s_dd_c[:, 1, 1] = res.s11_dd_cell
    s_dd_c[:, 1, 0] = s_dd_c[:, 0, 1] = res.s21_dd_cell
    g_odd, z_odd = extraer_parametros_modales_celda(f_cst, s_dd_c, l_cell_m, z0_port=50.0)

    s_cc_c = np.empty((len(f_cst), 2, 2), dtype=complex)
    s_cc_c[:, 0, 0] = s_cc_c[:, 1, 1] = res.s11_cc_cell
    s_cc_c[:, 1, 0] = s_cc_c[:, 0, 1] = res.s21_cc_cell
    g_even, z_even = extraer_parametros_modales_celda(f_cst, s_cc_c, l_cell_m, z0_port=50.0)

    # En semidominio: Z_dd = 2 * Z_odd (ref 100 Ohm), Z_cc = 0.5 * Z_even (ref 25 Ohm)
    zc_dd_cst = 2.0 * z_odd
    zc_cc_cst = 0.5 * z_even

    # Completación suave hasta DC usando anchor f_cst[0] = 0.5 GHz
    w_m = res.w_um * 1e-6
    t_m = t_um * 1e-6
    h_tot_m = (h1_um + t_um + h2_um) * 1e-6
    ancho_gnd = w_m + (s_um * 1e-6) + 10.0 * h_tot_m
    r_dc_dd = 2.0 / (sigma_cu * w_m * t_m)
    r_dc_cc = 0.5 / (sigma_cu * w_m * t_m) + 0.5 / (sigma_cu * ancho_gnd * t_m)

    f = np.asarray(f_objetivo_hz, dtype=float)
    f_0 = f_cst[0]

    def _interp_modo(g_c: np.ndarray, z_c: np.ndarray, r_dc: float) -> tuple[np.ndarray, np.ndarray]:
        a_c = np.real(g_c)
        b_c = np.imag(g_c)
        zr_c = np.real(z_c)
        zi_c = np.imag(z_c)

        f_hi = np.clip(f, f_0, f_cst[-1])
        alpha = np.interp(f_hi, f_cst, a_c)
        beta = np.interp(f_hi, f_cst, b_c)
        zr = np.interp(f_hi, f_cst, zr_c)
        zi = np.interp(f_hi, f_cst, zi_c)

        bajo = f < f_0
        if np.any(bajo):
            # Parámetros efectivos a f_0 para transición RLGC causal hacia DC
            z0_ref = z_c[0]
            g0_ref = g_c[0]
            z_ser0 = g0_ref * z0_ref
            y_par0 = g0_ref / z0_ref
            l_eff = np.imag(z_ser0) / (2.0 * np.pi * f_0)
            c_eff = np.imag(y_par0) / (2.0 * np.pi * f_0)
            r_ac0 = max(np.real(z_ser0), 0.0)
            g_ac0 = max(np.real(y_par0), 0.0)

            fb = f[bajo]
            wb = 2.0 * np.pi * fb
            r_b = r_dc + (r_ac0 - r_dc) * np.sqrt(np.maximum(fb, 0.0) / f_0)
            g_b = g_ac0 * (fb / f_0)
            z_sb = r_b + 1j * wb * l_eff
            y_pb = g_b + 1j * wb * c_eff
            g_b_eval = np.sqrt(z_sb * y_pb)
            alpha[bajo] = np.real(g_b_eval)
            beta[bajo] = np.imag(g_b_eval)
            ac_b = fb > 0.0
            zb = np.empty_like(g_b_eval)
            zb[ac_b] = np.sqrt(z_sb[ac_b] / y_pb[ac_b])
            zb[~ac_b] = np.inf + 0.0j
            zr[bajo] = np.real(zb)
            zi[bajo] = np.imag(zb)

        return alpha + 1j * beta, zr + 1j * zi

    gamma_dd, zc_dd = _interp_modo(g_odd, zc_dd_cst, r_dc_dd)
    gamma_cc, zc_cc = _interp_modo(g_even, zc_cc_cst, r_dc_cc)

    s11_dd, s21_dd = _s_2puertos_uniforme(f, gamma_dd, zc_dd, longitud_m, r_dc_dd * longitud_m, 2.0 * z0)
    s11_cc, s21_cc = _s_2puertos_uniforme(f, gamma_cc, zc_cc, longitud_m, r_dc_cc * longitud_m, 0.5 * z0)

    s11 = 0.5 * (s11_cc + s11_dd)
    s21 = 0.5 * (s21_cc + s21_dd)
    s31 = 0.5 * (s11_cc - s11_dd)
    s41 = 0.5 * (s21_cc - s21_dd)

    s4 = np.empty((len(f), 4, 4), dtype=complex)
    s4[:, 0, 0] = s4[:, 1, 1] = s4[:, 2, 2] = s4[:, 3, 3] = s11
    s4[:, 1, 0] = s4[:, 0, 1] = s4[:, 3, 2] = s4[:, 2, 3] = s21
    s4[:, 2, 0] = s4[:, 0, 2] = s4[:, 3, 1] = s4[:, 1, 3] = s31
    s4[:, 3, 0] = s4[:, 0, 3] = s4[:, 1, 2] = s4[:, 2, 1] = s41

    sv = np.linalg.svd(s4, compute_uv=False)
    info = {
        "max_sv": float(np.max(sv)),
        "z_dd_26ghz": float(np.real(zc_dd[np.argmin(np.abs(f - 26.5625e9))])),
        "il_nyq_db": float(-20.0 * np.log10(max(abs(s21_dd[np.argmin(np.abs(f - 26.5625e9))]), 1e-12))),
    }
    return s4, info


def ejecutar_celda_cst(
    etiqueta: str,
    laminado: str,
    w_um: float,
    steps: int,
    out_dir: Path,
    l_cell_mm: float = 1.0,
    s_um: float = 150.0,
    t_um: float = 18.0,
    h1_um: float = 100.0,
    h2_um: float = 100.0,
    modelo_dielectrico: str = "djordjevic_1t",
    modelo_rugosidad: str = "huray",
    rq_um: float | None = None,
    f_min_ghz: float = 0.5,
    f_max_ghz: float = 70.0,
    incluir_erd: bool = False,
    cst_app: object | None = None,
) -> ResultadoCSTCelda:
    """Construye y resuelve la celda 3D half-cell (odd + even) y archiva resultados en out_dir."""
    perfil = PERFILES_LAMINADO[laminado]
    if rq_um is None:
        rq_um = perfil.rq_nom_um

    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = out_dir / etiqueta
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "resumen_celda.json"

    # Reutilizar si ya existe en caché verificada
    s_odd_np = run_dir / "odd.s2p"
    s_even_np = run_dir / "even.s2p"
    if json_path.exists() and s_odd_np.exists() and s_even_np.exists():
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        f_o, so = leer_touchstone_s2p(s_odd_np)
        _, se = leer_touchstone_s2p(s_even_np)
        return ResultadoCSTCelda(
            etiqueta=etiqueta,
            laminado=laminado,
            w_um=w_um,
            l_cell_mm=l_cell_mm,
            steps_per_box=steps,
            modelo_dielectrico=modelo_dielectrico,
            modelo_rugosidad=modelo_rugosidad,
            rq_um=rq_um,
            n_tet_odd=int(meta["n_tet_odd"]),
            n_tet_even=int(meta["n_tet_even"]),
            version_cst=str(meta["version_cst"]),
            tiempo_s=float(meta["tiempo_s"]),
            z_dd_05ghz=float(meta["z_dd_05ghz"]),
            z_cc_05ghz=float(meta["z_cc_05ghz"]),
            f_ghz_cst=f_o / 1e9,
            s11_dd_cell=0.5 * (so[:, 0, 0] + so[:, 1, 1]),
            s21_dd_cell=0.5 * (so[:, 1, 0] + so[:, 0, 1]),
            s11_cc_cell=0.5 * (se[:, 0, 0] + se[:, 1, 1]),
            s21_cc_cell=0.5 * (se[:, 1, 0] + se[:, 0, 1]),
            dir_archivo=str(run_dir),
        )

    t0 = time.perf_counter()
    tag_short = datetime.now(timezone.utc).strftime("%H%M%S")
    n_odd, ver, f_o, so, cst_o, s2p_o = _correr_modo_cst(
        tag_limpio=tag_short,
        modo="odd",
        laminado=laminado,
        w_um=w_um,
        s_um=s_um,
        t_um=t_um,
        h1_um=h1_um,
        h2_um=h2_um,
        l_cell_mm=l_cell_mm,
        steps=steps,
        modelo_dielectrico=modelo_dielectrico,
        modelo_rugosidad=modelo_rugosidad,
        rq_um=rq_um,
        f_min_ghz=f_min_ghz,
        f_max_ghz=f_max_ghz,
        incluir_erd=incluir_erd,
        cst_app=cst_app,
    )
    n_even, _, f_e, se, cst_e, s2p_e = _correr_modo_cst(
        tag_limpio=tag_short,
        modo="even",
        laminado=laminado,
        w_um=w_um,
        s_um=s_um,
        t_um=t_um,
        h1_um=h1_um,
        h2_um=h2_um,
        l_cell_mm=l_cell_mm,
        steps=steps,
        modelo_dielectrico=modelo_dielectrico,
        modelo_rugosidad=modelo_rugosidad,
        rq_um=rq_um,
        f_min_ghz=f_min_ghz,
        f_max_ghz=f_max_ghz,
        incluir_erd=incluir_erd,
        cst_app=cst_app,
    )
    elapsed = time.perf_counter() - t0

    if len(f_o) != len(f_e) or not np.allclose(f_o, f_e):
        # Reinterpolar par sobre grilla impar por seguridad
        s_even_i = np.empty_like(so)
        for i in range(2):
            for j in range(2):
                s_even_i[:, i, j] = np.interp(f_o, f_e, se[:, i, j].real) + 1j * np.interp(f_o, f_e, se[:, i, j].imag)
        se = s_even_i

    _, z_odd = extraer_parametros_modales_celda(f_o, so, l_cell_mm * 1e-3, z0_port=50.0)
    _, z_even = extraer_parametros_modales_celda(f_o, se, l_cell_mm * 1e-3, z0_port=50.0)
    z_dd_05 = float(np.real(2.0 * z_odd[0]))
    z_cc_05 = float(np.real(0.5 * z_even[0]))

    shutil.copy2(s2p_o, s_odd_np)
    shutil.copy2(s2p_e, s_even_np)
    shutil.copy2(cst_o, run_dir / "odd.cst")
    shutil.copy2(cst_e, run_dir / "even.cst")
    # Limpiar carpetas temporales cortas en CST_WORK_DIR
    for p in (cst_o.parent, cst_e.parent):
        shutil.rmtree(p, ignore_errors=True)

    meta = {
        "etiqueta": etiqueta,
        "laminado": laminado,
        "w_um": w_um,
        "l_cell_mm": l_cell_mm,
        "steps_per_box": steps,
        "modelo_dielectrico": modelo_dielectrico,
        "modelo_rugosidad": modelo_rugosidad,
        "rq_um": rq_um,
        "n_tet_odd": n_odd,
        "n_tet_even": n_even,
        "version_cst": ver,
        "tiempo_s": elapsed,
        "z_dd_05ghz": z_dd_05,
        "z_cc_05ghz": z_cc_05,
        "en_limite_le": bool(n_odd < LIMITE_CELDAS_LE and n_even < LIMITE_CELDAS_LE),
    }
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return ResultadoCSTCelda(
        etiqueta=etiqueta,
        laminado=laminado,
        w_um=w_um,
        l_cell_mm=l_cell_mm,
        steps_per_box=steps,
        modelo_dielectrico=modelo_dielectrico,
        modelo_rugosidad=modelo_rugosidad,
        rq_um=rq_um,
        n_tet_odd=n_odd,
        n_tet_even=n_even,
        version_cst=ver,
        tiempo_s=elapsed,
        z_dd_05ghz=z_dd_05,
        z_cc_05ghz=z_cc_05,
        f_ghz_cst=f_o / 1e9,
        s11_dd_cell=0.5 * (so[:, 0, 0] + so[:, 1, 1]),
        s21_dd_cell=0.5 * (so[:, 1, 0] + so[:, 0, 1]),
        s11_cc_cell=0.5 * (se[:, 0, 0] + se[:, 1, 1]),
        s21_cc_cell=0.5 * (se[:, 1, 0] + se[:, 0, 1]),
        dir_archivo=str(run_dir),
    )
