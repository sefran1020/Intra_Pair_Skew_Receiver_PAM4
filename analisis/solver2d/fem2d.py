"""Solver electrostático 2D por elementos finitos P1 para stripline diferencial.

Calcula las matrices modales en vacío y en dieléctrico (C_dd, C_cc, L_ext_dd, L_ext_cc,
Z_dd, Z_cc, velocidad de fase) mediante la forma variacional de energía de Dirichlet en
el semidominio derecho, y los factores geométricos por cara conductora A_{i,m} mediante
la regla de inductancia incremental variacional (identidad de Hadamard equivalente a
Sun et al., 2024, ecs. 10-11), con verificación cruzada por flujo superficial directo.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.optimize import brentq
from scipy.sparse.linalg import spsolve
from scipy.special import ellipk

from .malla import (
    GeometriaStripline,
    Malla2D,
    construir_malla_desde_ejes,
    generar_malla_semidominio,
)

C0 = 299_792_458.0
MU0 = 4.0e-7 * np.pi
EPS0 = 1.0 / (MU0 * C0 * C0)
ETA0 = MU0 * C0

CARAS_CONDUCTORAS = ("trace_top", "trace_bot", "trace_sides", "gnd_top", "gnd_bot")


@dataclass(frozen=True)
class ResultadoFEM2D:
    """Parámetros por unidad de longitud extraídos del solver 2D."""

    geometria: GeometriaStripline
    nivel_malla: int
    n_nodos: int
    n_triangulos: int
    eps_r_ref: float
    c_odd_vac: float
    c_even_vac: float
    c_odd_diel: float
    c_even_diel: float
    c_dd_vac: float
    c_cc_vac: float
    l_ext_dd: float
    l_ext_cc: float
    z_dd: float
    z_cc: float
    vp_dd: float
    vp_cc: float
    factores_a_dd: dict[str, float]
    factores_a_cc: dict[str, float]
    factores_a_dd_flujo: dict[str, float]
    factores_a_cc_flujo: dict[str, float]


def ensamblar_rigidez_p1(
    nodos: np.ndarray,
    triangulos: np.ndarray,
    eps_tri: np.ndarray,
) -> sparse.csr_matrix:
    """Ensambla de forma vectorizada la matriz de rigidez electrostática K(eps)."""
    p0 = nodos[triangulos[:, 0]]
    p1 = nodos[triangulos[:, 1]]
    p2 = nodos[triangulos[:, 2]]

    det2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    area = 0.5 * np.abs(det2)
    if np.any(area <= 0.0):
        raise ValueError("La malla contiene triángulos degenerados de área nula.")

    b = np.column_stack([p1[:, 1] - p2[:, 1], p2[:, 1] - p0[:, 1], p0[:, 1] - p1[:, 1]])
    c = np.column_stack([p2[:, 0] - p1[:, 0], p0[:, 0] - p2[:, 0], p1[:, 0] - p0[:, 0]])

    factor = EPS0 * eps_tri / (4.0 * area)
    ke = factor[:, None, None] * (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :])

    ii = np.repeat(triangulos, 3, axis=1).ravel()
    jj = np.tile(triangulos, (1, 3)).ravel()
    vv = ke.ravel()

    n_nodos = nodos.shape[0]
    k_mat = sparse.coo_matrix((vv, (ii, jj)), shape=(n_nodos, n_nodos)).tocsr()
    return k_mat


def _resolver_modo(
    k_mat: sparse.csr_matrix,
    malla: Malla2D,
    modo: str,
) -> tuple[float, np.ndarray]:
    """Resuelve el potencial phi en el semidominio y devuelve (C_modo, phi)."""
    if modo == "odd":
        dirichlet = (
            malla.nodos_pista
            | malla.nodos_gnd_inf
            | malla.nodos_gnd_sup
            | malla.nodos_pared_lat
            | malla.nodos_simetria
        )
    elif modo == "even":
        dirichlet = (
            malla.nodos_pista
            | malla.nodos_gnd_inf
            | malla.nodos_gnd_sup
            | malla.nodos_pared_lat
        )
    else:
        raise ValueError(f"Modo desconocido: {modo}")

    phi = np.zeros(malla.n_nodos, dtype=float)
    phi[malla.nodos_pista] = 1.0

    libres = ~dirichlet
    k_ff = k_mat[libres][:, libres].tocsc()
    k_fd = k_mat[libres][:, dirichlet]
    rhs = -(k_fd @ phi[dirichlet])
    phi[libres] = spsolve(k_ff, rhs)

    c_modo = float(phi @ (k_mat @ phi))
    return c_modo, phi


def _capacitancia_vacio_ejes(
    xs: np.ndarray,
    ys: np.ndarray,
    geom: GeometriaStripline,
) -> tuple[float, float]:
    """Calcula (C_odd_vac, C_even_vac) para una rejilla (xs, ys) dada."""
    malla = construir_malla_desde_ejes(xs, ys, geom)
    eps_vac = np.ones(malla.n_triangulos, dtype=float)
    k_vac = ensamblar_rigidez_p1(malla.nodos, malla.triangulos, eps_vac)
    c_odd, _ = _resolver_modo(k_vac, malla, "odd")
    c_even, _ = _resolver_modo(k_vac, malla, "even")
    return c_odd, c_even


def _perturbar_eje(coords: np.ndarray, objetivo: float, desplazamiento: float) -> np.ndarray:
    """Desplaza suavemente una línea de rejilla y las adyacentes en una vecindad local."""
    out = coords.copy()
    idx = int(np.argmin(np.abs(coords - objetivo)))
    if abs(coords[idx] - objetivo) > 1e-11 * max(1.0, abs(objetivo)):
        raise ValueError("La coordenada objetivo no coincide con una línea de malla.")
    # Desplazar solo la línea exacta; la malla graduada tiene paso > 10 * delta cerca de bordes
    out[idx] = objetivo + desplazamiento
    if idx > 0 and out[idx] <= out[idx - 1]:
        raise ValueError("Desplazamiento excede el paso de malla inferior.")
    if idx < len(out) - 1 and out[idx] >= out[idx + 1]:
        raise ValueError("Desplazamiento excede el paso de malla superior.")
    return out


def _factores_inductancia_incremental(
    malla: Malla2D,
    l_ext_dd: float,
    l_ext_cc: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Calcula A_{i,m} = (1/mu0) dL_{ext,m}/dn_i por diferencia centrada variacional.

    Al perturbar únicamente las líneas de contorno sobre la misma conectividad se cancela
    el ruido de remallado. La orientación de la normal entrante al conductor aumenta el
    espacio dieléctrico (incrementando L_ext).
    """
    geom = malla.geometria
    xs = malla.xs
    ys = malla.ys

    idx_x1 = int(np.argmin(np.abs(xs - geom.x_pista_izq)))
    idx_x2 = int(np.argmin(np.abs(xs - geom.x_pista_der)))
    idx_y1 = int(np.argmin(np.abs(ys - geom.y_pista_inf)))
    idx_y2 = int(np.argmin(np.abs(ys - geom.y_pista_sup)))

    h_min = min(
        xs[idx_x1] - xs[idx_x1 - 1],
        xs[idx_x1 + 1] - xs[idx_x1],
        xs[idx_x2] - xs[idx_x2 - 1],
        xs[idx_x2 + 1] - xs[idx_x2],
        ys[idx_y1] - ys[idx_y1 - 1],
        ys[idx_y1 + 1] - ys[idx_y1],
        ys[idx_y2] - ys[idx_y2 - 1],
        ys[idx_y2 + 1] - ys[idx_y2],
        ys[1] - ys[0],
        ys[-1] - ys[-2],
    )
    delta = min(1e-3 * min(geom.w, geom.t, geom.h1, geom.h2), 0.1 * h_min)

    def l_desde_ejes(xs_p: np.ndarray, ys_p: np.ndarray, g_p: GeometriaStripline) -> tuple[float, float]:
        c_odd, c_even = _capacitancia_vacio_ejes(xs_p, ys_p, g_p)
        return 2.0 * (MU0 * EPS0 / c_odd), 0.5 * (MU0 * EPS0 / c_even)

    def deriv_cara(xs_p: np.ndarray, ys_p: np.ndarray, g_p: GeometriaStripline,
                   xs_m: np.ndarray, ys_m: np.ndarray, g_m: GeometriaStripline) -> tuple[float, float]:
        ld_p, lc_p = l_desde_ejes(xs_p, ys_p, g_p)
        ld_m, lc_m = l_desde_ejes(xs_m, ys_m, g_m)
        return (ld_p - ld_m) / (2.0 * delta * MU0), (lc_p - lc_m) / (2.0 * delta * MU0)

    a_dd: dict[str, float] = {}
    a_cc: dict[str, float] = {}

    # trace_top: retroceso hacia abajo (-delta en y2) => t - delta, h2 + delta
    g_p = GeometriaStripline(geom.w, geom.s, geom.t - delta, geom.h1, geom.h2 + delta, geom.d_lat)
    g_m = GeometriaStripline(geom.w, geom.s, geom.t + delta, geom.h1, geom.h2 - delta, geom.d_lat)
    a_dd["trace_top"], a_cc["trace_top"] = deriv_cara(
        xs, _perturbar_eje(ys, geom.y_pista_sup, -delta), g_p,
        xs, _perturbar_eje(ys, geom.y_pista_sup, +delta), g_m,
    )

    # trace_bot: retroceso hacia arriba (+delta en y1) => h1 + delta, t - delta
    g_p = GeometriaStripline(geom.w, geom.s, geom.t - delta, geom.h1 + delta, geom.h2, geom.d_lat)
    g_m = GeometriaStripline(geom.w, geom.s, geom.t + delta, geom.h1 - delta, geom.h2, geom.d_lat)
    a_dd["trace_bot"], a_cc["trace_bot"] = deriv_cara(
        xs, _perturbar_eje(ys, geom.y_pista_inf, +delta), g_p,
        xs, _perturbar_eje(ys, geom.y_pista_inf, -delta), g_m,
    )

    # trace_sides: ambas paredes verticales retroceden hacia el interior de la pista (+delta en x1, -delta en x2)
    g_p = GeometriaStripline(geom.w - 2.0 * delta, geom.s + 2.0 * delta, geom.t, geom.h1, geom.h2, geom.d_lat)
    g_m = GeometriaStripline(geom.w + 2.0 * delta, geom.s - 2.0 * delta, geom.t, geom.h1, geom.h2, geom.d_lat)
    xs_p = _perturbar_eje(_perturbar_eje(xs, geom.x_pista_izq, +delta), geom.x_pista_der, -delta)
    xs_m = _perturbar_eje(_perturbar_eje(xs, geom.x_pista_izq, -delta), geom.x_pista_der, +delta)
    a_dd["trace_sides"], a_cc["trace_sides"] = deriv_cara(xs_p, ys, g_p, xs_m, ys, g_m)

    # gnd_bot: plano inferior retrocede hacia abajo (-delta en y=0, manteniendo pista y plano sup fijos => h1 + delta)
    # Al desplazar y=0 -> -delta y mantener el resto, shift todo en +delta equivale a h1 + delta en coordenadas [0, H+delta]
    ys_gp = ys + delta
    ys_gp[0] = 0.0
    g_p = GeometriaStripline(geom.w, geom.s, geom.t, geom.h1 + delta, geom.h2, geom.d_lat)
    ys_gm = ys - delta
    ys_gm[0] = 0.0
    g_m = GeometriaStripline(geom.w, geom.s, geom.t, geom.h1 - delta, geom.h2, geom.d_lat)
    a_dd["gnd_bot"], a_cc["gnd_bot"] = deriv_cara(xs, ys_gp, g_p, xs, ys_gm, g_m)

    # gnd_top: plano superior retrocede hacia arriba (+delta en y=H) => h2 + delta
    g_p = GeometriaStripline(geom.w, geom.s, geom.t, geom.h1, geom.h2 + delta, geom.d_lat)
    g_m = GeometriaStripline(geom.w, geom.s, geom.t, geom.h1, geom.h2 - delta, geom.d_lat)
    a_dd["gnd_top"], a_cc["gnd_top"] = deriv_cara(
        xs, _perturbar_eje(ys, geom.altura_total, +delta), g_p,
        xs, _perturbar_eje(ys, geom.altura_total, -delta), g_m,
    )

    _ = (l_ext_dd, l_ext_cc)
    return a_dd, a_cc


def factores_superficiales_flujo(
    malla: Malla2D,
    phi_vac: np.ndarray,
    c_modo_vac: float,
    factor_escala_modo: float,
) -> dict[str, float]:
    """Calcula A_{i,m} integrando directamente |grad(phi)|^2 sobre las aristas frontera.

    Sirve como comprobación cruzada de la identidad de Hadamard frente al método
    variacional de inductancia incremental. Para una pista a phi = 1 V,
    A_{i,m} = factor_escala_modo * (eps0^2 / C_modo^2) * sum_{aristas in Gamma_i} |grad(phi)|^2 dl,
    donde factor_escala_modo = 2.0 para modo diferencial (dd) y 0.5 para modo común (cc).
    """
    geom = malla.geometria
    nodos = malla.nodos
    tri = malla.triangulos

    p0 = nodos[tri[:, 0]]
    p1 = nodos[tri[:, 1]]
    p2 = nodos[tri[:, 2]]
    det2 = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    b = np.column_stack([p1[:, 1] - p2[:, 1], p2[:, 1] - p0[:, 1], p0[:, 1] - p1[:, 1]])
    c = np.column_stack([p2[:, 0] - p1[:, 0], p0[:, 0] - p2[:, 0], p1[:, 0] - p0[:, 0]])
    phi_t = phi_vac[tri]
    gx = np.sum(b * phi_t, axis=1) / det2
    gy = np.sum(c * phi_t, axis=1) / det2
    grad2 = gx * gx + gy * gy

    x1, x2 = geom.x_pista_izq, geom.x_pista_der
    y1, y2, ymax = geom.y_pista_inf, geom.y_pista_sup, geom.altura_total
    tol = 1e-11 * max(ymax, x2)

    # Extraer los 3 pares de vértices de cada triángulo
    e_pairs = [(0, 1), (1, 2), (2, 0)]
    acums = {cara: 0.0 for cara in CARAS_CONDUCTORAS}

    for i0, i1 in e_pairs:
        pa = nodos[tri[:, i0]]
        pb = nodos[tri[:, i1]]
        xm = 0.5 * (pa[:, 0] + pb[:, 0])
        ym = 0.5 * (pa[:, 1] + pb[:, 1])
        dl = np.hypot(pb[:, 0] - pa[:, 0], pb[:, 1] - pa[:, 1])

        m_top = (np.abs(pa[:, 1] - y2) <= tol) & (np.abs(pb[:, 1] - y2) <= tol) & (xm >= x1) & (xm <= x2)
        m_bot = (np.abs(pa[:, 1] - y1) <= tol) & (np.abs(pb[:, 1] - y1) <= tol) & (xm >= x1) & (xm <= x2)
        m_side_l = (np.abs(pa[:, 0] - x1) <= tol) & (np.abs(pb[:, 0] - x1) <= tol) & (ym >= y1) & (ym <= y2)
        m_side_r = (np.abs(pa[:, 0] - x2) <= tol) & (np.abs(pb[:, 0] - x2) <= tol) & (ym >= y1) & (ym <= y2)
        m_gbot = (np.abs(pa[:, 1]) <= tol) & (np.abs(pb[:, 1]) <= tol)
        m_gtop = (np.abs(pa[:, 1] - ymax) <= tol) & (np.abs(pb[:, 1] - ymax) <= tol)

        acums["trace_top"] += float(np.sum(grad2[m_top] * dl[m_top]))
        acums["trace_bot"] += float(np.sum(grad2[m_bot] * dl[m_bot]))
        acums["trace_sides"] += float(np.sum(grad2[m_side_l] * dl[m_side_l]) + np.sum(grad2[m_side_r] * dl[m_side_r]))
        acums["gnd_bot"] += float(np.sum(grad2[m_gbot] * dl[m_gbot]))
        acums["gnd_top"] += float(np.sum(grad2[m_gtop] * dl[m_gtop]))

    pref = factor_escala_modo * (EPS0 / c_modo_vac) ** 2
    return {k: pref * v for k, v in acums.items()}


def resolver_seccion_2d(
    geom: GeometriaStripline,
    eps_r: float = 1.0,
    nivel_malla: int = 4,
    grading: float = 2.8,
    calcular_factores_a: bool = True,
) -> ResultadoFEM2D:
    """Resuelve la sección transversal 2D en vacío y en medio dieléctrico homogéneo eps_r."""
    malla = generar_malla_semidominio(geom, nivel_malla=nivel_malla, grading=grading)
    eps_vac = np.ones(malla.n_triangulos, dtype=float)
    k_vac = ensamblar_rigidez_p1(malla.nodos, malla.triangulos, eps_vac)

    c_odd_vac, phi_odd_vac = _resolver_modo(k_vac, malla, "odd")
    c_even_vac, phi_even_vac = _resolver_modo(k_vac, malla, "even")

    c_odd_diel = eps_r * c_odd_vac
    c_even_diel = eps_r * c_even_vac

    c_dd_vac = 0.5 * c_odd_vac
    c_cc_vac = 2.0 * c_even_vac
    l_ext_dd = 2.0 * (MU0 * EPS0 / c_odd_vac)
    l_ext_cc = 0.5 * (MU0 * EPS0 / c_even_vac)

    c_dd_diel = eps_r * c_dd_vac
    c_cc_diel = eps_r * c_cc_vac

    z_dd = float(np.sqrt(l_ext_dd / c_dd_diel))
    z_cc = float(np.sqrt(l_ext_cc / c_cc_diel))
    vp_dd = float(1.0 / np.sqrt(l_ext_dd * c_dd_diel))
    vp_cc = float(1.0 / np.sqrt(l_ext_cc * c_cc_diel))

    if calcular_factores_a:
        a_dd, a_cc = _factores_inductancia_incremental(malla, l_ext_dd, l_ext_cc)
        a_dd_flujo = factores_superficiales_flujo(malla, phi_odd_vac, c_odd_vac, 2.0)
        a_cc_flujo = factores_superficiales_flujo(malla, phi_even_vac, c_even_vac, 0.5)
    else:
        a_dd = {k: 0.0 for k in CARAS_CONDUCTORAS}
        a_cc = {k: 0.0 for k in CARAS_CONDUCTORAS}
        a_dd_flujo = dict(a_dd)
        a_cc_flujo = dict(a_cc)

    return ResultadoFEM2D(
        geometria=geom,
        nivel_malla=nivel_malla,
        n_nodos=malla.n_nodos,
        n_triangulos=malla.n_triangulos,
        eps_r_ref=float(eps_r),
        c_odd_vac=c_odd_vac,
        c_even_vac=c_even_vac,
        c_odd_diel=c_odd_diel,
        c_even_diel=c_even_diel,
        c_dd_vac=c_dd_vac,
        c_cc_vac=c_cc_vac,
        l_ext_dd=l_ext_dd,
        l_ext_cc=l_ext_cc,
        z_dd=z_dd,
        z_cc=z_cc,
        vp_dd=vp_dd,
        vp_cc=vp_cc,
        factores_a_dd=a_dd,
        factores_a_cc=a_cc,
        factores_a_dd_flujo=a_dd_flujo,
        factores_a_cc_flujo=a_cc_flujo,
    )


def resolver_capacitancia_compleja_erd_fem(
    geom: GeometriaStripline,
    eps_bulk: np.ndarray | complex,
    eps_erd: np.ndarray | complex,
    tr_m: float,
    nivel_malla: int = 4,
    grading: float = 2.8,
    incluir_lados_erd: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Resuelve directamente por FEM 2D la capacitancia compleja con capas ERD malladas.

    Sirve para el modelo ERD exacto en 2D y para contrastar la fórmula analítica
    de frontera delgada. Devuelve (C_dd_compleja, C_cc_compleja) en [F/m].
    """
    malla = generar_malla_semidominio(
        geom,
        nivel_malla=nivel_malla,
        grading=grading,
        capas_erd=tr_m,
        incluir_lados_erd=incluir_lados_erd,
    )
    eps_bulk_arr = np.atleast_1d(np.asarray(eps_bulk, dtype=complex))
    eps_erd_arr = np.atleast_1d(np.asarray(eps_erd, dtype=complex))
    en_erd = malla.regiones > 0

    c_dd_out = np.empty(len(eps_bulk_arr), dtype=complex)
    c_cc_out = np.empty(len(eps_bulk_arr), dtype=complex)

    # Descomposición lineal K(eps) = eps_bulk * K_bulk_unit + eps_erd * K_erd_unit
    k_bulk_u = ensamblar_rigidez_p1(malla.nodos, malla.triangulos, (~en_erd).astype(float))
    k_erd_u = ensamblar_rigidez_p1(malla.nodos, malla.triangulos, en_erd.astype(float))

    for idx in range(len(eps_bulk_arr)):
        k_c = eps_bulk_arr[idx] * k_bulk_u + eps_erd_arr[idx] * k_erd_u
        c_odd_c = _resolver_modo_complejo(k_c, malla, "odd")
        c_even_c = _resolver_modo_complejo(k_c, malla, "even")
        c_dd_out[idx] = 0.5 * c_odd_c
        c_cc_out[idx] = 2.0 * c_even_c

    return c_dd_out, c_cc_out


def _resolver_modo_complejo(
    k_mat: sparse.csr_matrix,
    malla: Malla2D,
    modo: str,
) -> complex:
    if modo == "odd":
        dirichlet = (
            malla.nodos_pista
            | malla.nodos_gnd_inf
            | malla.nodos_gnd_sup
            | malla.nodos_pared_lat
            | malla.nodos_simetria
        )
    else:
        dirichlet = (
            malla.nodos_pista
            | malla.nodos_gnd_inf
            | malla.nodos_gnd_sup
            | malla.nodos_pared_lat
        )
    phi = np.zeros(malla.n_nodos, dtype=complex)
    phi[malla.nodos_pista] = 1.0 + 0.0j
    libres = ~dirichlet
    k_ff = k_mat[libres][:, libres].tocsc()
    k_fd = k_mat[libres][:, dirichlet]
    rhs = -(k_fd @ phi[dirichlet])
    phi[libres] = spsolve(k_ff, rhs)
    # Forma bilineal sin conjugar phi^T K phi = sum eps_e |grad phi|^2 A_e
    return complex(phi @ (k_mat @ phi))


def solucion_cohn_delgada(
    w: float,
    s: float,
    b: float,
    eps_r: float = 1.0,
) -> tuple[float, float]:
    """Solución analítica exacta de Cohn (1955) para striplines acopladas de espesor cero.

    Parámetros:
        w: ancho de cada pista [m]
        s: separación borde a borde [m]
        b: distancia total entre planos de tierra [m]
        eps_r: permitividad relativa homogénea
    Devuelve:
        (Z_dd, Z_cc) en ohmios.
    """
    arg1 = np.pi * w / (2.0 * b)
    arg2 = np.pi * (w + s) / (2.0 * b)
    ke = np.tanh(arg1) * np.tanh(arg2)
    ko = np.tanh(arg1) / np.tanh(arg2)

    pref = 30.0 * np.pi / np.sqrt(eps_r)
    z0e = pref * float(ellipk(1.0 - ke * ke) / ellipk(ke * ke))
    z0o = pref * float(ellipk(1.0 - ko * ko) / ellipk(ko * ko))
    return 2.0 * z0o, 0.5 * z0e


def ajustar_ancho_diferencial(
    z_dd_objetivo: float,
    s: float,
    t: float,
    h1: float,
    h2: float,
    eps_r: float,
    nivel_malla: int = 3,
    w_min: float = 20e-6,
    w_max: float = 1e-3,
) -> float:
    """Encuentra el ancho de pista w [m] que produce Z_dd = z_dd_objetivo."""

    def residuo(w_val: float) -> float:
        g = GeometriaStripline(w=w_val, s=s, t=t, h1=h1, h2=h2)
        res = resolver_seccion_2d(g, eps_r=eps_r, nivel_malla=nivel_malla, calcular_factores_a=False)
        return res.z_dd - z_dd_objetivo

    return float(brentq(residuo, w_min, w_max, xtol=1e-9, rtol=1e-6))
