"""Modelos analíticos de dieléctrico y rugosidad del cobre para el solver 2D.

Implementa:
- Perfiles nominales trazables de laminados (Megtron 6 R-5775(N) y FR-4 Shengyi S1000H).
- Tres modelos dieléctricos: Djordjevic-Sarkar de 1 término, de 2 términos (Yong et al., 2020)
  y tabulado PCHIP (Zhang et al., 2010), con desplazamientos paramétricos (delta_dk, rel_df).
- Cuatro modelos de rugosidad (+ liso): Hammerstad-Jensen (1980), Cannonball-Huray
  (Huray 2007; Simonovich 2015), gradiente normal-CDF (Chen 2018; Gold 2019) y capa
  dieléctrica efectiva de rugosidad ERD (Koledintseva 2015).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import lsq_linear
from scipy.special import erf

from .fem2d import C0, EPS0, MU0

SIGMA_CU = 5.8e7


@dataclass(frozen=True)
class PerfilLaminado:
    """Datos trazables de fabricante para un laminado de PCB."""

    nombre: str
    fuente: str
    f_ghz: np.ndarray
    dk: np.ndarray
    df: np.ndarray
    f_ancla_ghz: float
    dk_ancla: float
    df_ancla: float
    erd_dk_mult: float = 2.5
    erd_df: float = 0.10
    rz_nom_um: float = 0.0
    rz_min_um: float = 0.0
    rz_max_um: float = 0.0
    rq_nom_um: float = 0.0
    rq_min_um: float = 0.0
    rq_max_um: float = 0.0
    fuente_cobre: str = ""


_INV_2_SQRT3 = 1.0 / (2.0 * 3.0**0.5)  # Conversión triangular Rq = Rz / (2*sqrt(3))


PERFILES_LAMINADO: dict[str, PerfilLaminado] = {
    # Panasonic MEGTRON 6 R-5775(N), 0.100 mm, 1x2013, RC56 (medido 1-58 GHz; ext. 64-70 GHz)
    # Cobre H-VLP 18 um (1/2 oz): Furukawa FT1-UP Rz=1.40 um, rango [1.04, 1.81] um (Koledintseva 2015 / FT1-UP / FZ-WS / BF-NN)
    "megtron6": PerfilLaminado(
        nombre="Panasonic MEGTRON 6 R-5775(N)",
        fuente="CDS_MEGTRON6_R-5775(N)_220401.pdf (1-58 GHz medido)",
        f_ghz=np.array([1.0, 13.0, 24.0, 36.0, 47.0, 58.0, 64.0, 70.0]),
        dk=np.array([3.40, 3.34, 3.34, 3.34, 3.34, 3.34, 3.34, 3.34]),
        df=np.array([0.0020, 0.0037, 0.0040, 0.0042, 0.0044, 0.0046, 0.0047091, 0.0048182]),
        f_ancla_ghz=13.0,
        dk_ancla=3.34,
        df_ancla=0.0037,
        rz_nom_um=1.40,
        rz_min_um=1.04,
        rz_max_um=1.81,
        rq_nom_um=1.40 * _INV_2_SQRT3,
        rq_min_um=1.04 * _INV_2_SQRT3,
        rq_max_um=1.81 * _INV_2_SQRT3,
        fuente_cobre="Furukawa FT1-UP / FZ-WS, Circuit Foil BF-NN / BF-ANP, Koledintseva (2015)",
    ),
    # Shengyi S1000H, core 0.100 mm, 1x2116, RC49 (tabla oficial 1-10 GHz)
    # Cobre RTF 18 um (1/2 oz): Rz=3.60 um, rango [2.50, 5.00] um (Circuit Foil BF-TZA / TZA-B / LPT-TZA, Koledintseva 2015)
    "fr4": PerfilLaminado(
        nombre="Shengyi S1000H (FR-4)",
        fuente="Shengyi S1000H tabla por construccion (1-10 GHz)",
        f_ghz=np.array([1.0, 3.0, 5.0, 10.0]),
        dk=np.array([4.68, 4.61, 4.59, 4.59]),
        df=np.array([0.016, 0.016, 0.017, 0.017]),
        f_ancla_ghz=10.0,
        dk_ancla=4.59,
        df_ancla=0.017,
        rz_nom_um=3.60,
        rz_min_um=2.50,
        rz_max_um=5.00,
        rq_nom_um=3.60 * _INV_2_SQRT3,
        rq_min_um=2.50 * _INV_2_SQRT3,
        rq_max_um=5.00 * _INV_2_SQRT3,
        fuente_cobre="Circuit Foil TZA-B / BF-TZA / LPT-TZA, Koledintseva (2015)",
    ),
}


def rz_a_rq_triangular(rz_um: float) -> float:
    """Convierte Rz (10 puntos) a Rq RMS bajo perfil triangular (Simonovich, 2015)."""
    return float(rz_um) / (2.0 * np.sqrt(3.0))


def rq_a_rz_triangular(rq_um: float) -> float:
    """Convierte Rq RMS a Rz equivalente de perfil triangular."""
    return 2.0 * np.sqrt(3.0) * float(rq_um)


def profundidad_piel(f_hz: np.ndarray, sigma: float = SIGMA_CU) -> np.ndarray:
    """Profundidad de piel delta(f) [m] evitando división por cero en DC."""
    f = np.maximum(np.asarray(f_hz, dtype=float), 1.0)
    return np.sqrt(2.0 / (2.0 * np.pi * f * MU0 * sigma))


# ---------------------------------------------------------------------------
# Modelos dieléctricos complejos eps_r(f) = eps'(f) - j * eps''(f)
# ---------------------------------------------------------------------------

def _termino_djordjevic(w: np.ndarray, f1_hz: float, f2_hz: float) -> np.ndarray:
    w1 = 2.0 * np.pi * f1_hz
    w2 = 2.0 * np.pi * f2_hz
    return np.log((w2 + 1j * w) / (w1 + 1j * w)) / np.log(w2 / w1)


def djordjevic_1t(
    f_hz: np.ndarray,
    dk_ancla: float,
    df_ancla: float,
    f_ancla_hz: float,
    f1_hz: float = 1.0e3,
    f2_hz: float = 1.0e12,
) -> np.ndarray:
    """Modelo causal de Djordjevic-Sarkar de un término anclado exactamente en f_ancla."""
    f = np.asarray(f_hz, dtype=float)
    w = 2.0 * np.pi * f
    w0 = 2.0 * np.pi * f_ancla_hz

    g0 = _termino_djordjevic(np.array([w0]), f1_hz, f2_hz)[0]
    a0 = float(np.real(g0))
    b0 = float(-np.imag(g0))
    delta_eps = (dk_ancla * df_ancla) / b0
    eps_inf = dk_ancla - delta_eps * a0

    g = _termino_djordjevic(w, f1_hz, f2_hz)
    return eps_inf + delta_eps * g


def ajustar_djordjevic_2t(
    f_anclas_hz: np.ndarray,
    dk_anclas: np.ndarray,
    df_anclas: np.ndarray,
    f1_1_hz: float = 1.0e3,
    f2_hz: float = 1.0e12,
) -> tuple[float, float, float, float]:
    """Ajusta (eps_inf, delta_eps_1, delta_eps_2, f1_2_hz) con restricciones pasivas."""
    w_a = 2.0 * np.pi * np.asarray(f_anclas_hz, dtype=float)
    eps_p = np.asarray(dk_anclas, dtype=float)
    eps_pp = eps_p * np.asarray(df_anclas, dtype=float)

    g1 = _termino_djordjevic(w_a, f1_1_hz, f2_hz)
    escala_re = 1.0 / np.maximum(np.mean(eps_p), 1.0)
    escala_im = 1.0 / np.maximum(np.mean(eps_pp), 1e-4)

    y_vec = np.concatenate([eps_p * escala_re, eps_pp * escala_im])
    n_a = len(w_a)

    mejor_costo = np.inf
    mejor_params = (float(eps_p[-1]), 0.0, 0.0, 15.0e9)

    for f1_2 in np.geomspace(1.0e9, 45.0e9, 25):
        g2 = _termino_djordjevic(w_a, float(f1_2), f2_hz)
        a_mat = np.zeros((2 * n_a, 3), dtype=float)
        # Parte real: eps_inf + d1*Re(g1) + d2*Re(g2)
        a_mat[:n_a, 0] = escala_re
        a_mat[:n_a, 1] = np.real(g1) * escala_re
        a_mat[:n_a, 2] = np.real(g2) * escala_re
        # Parte imaginaria positiva (eps'' = -Im(eps)): 0 + d1*(-Im(g1)) + d2*(-Im(g2))
        a_mat[n_a:, 1] = (-np.imag(g1)) * escala_im
        a_mat[n_a:, 2] = (-np.imag(g2)) * escala_im

        sol = lsq_linear(a_mat, y_vec, bounds=([1.0, 0.0, 0.0], [np.inf, np.inf, np.inf]))
        if sol.cost < mejor_costo:
            mejor_costo = float(sol.cost)
            eps_inf, d1, d2 = (float(sol.x[0]), float(sol.x[1]), float(sol.x[2]))
            mejor_params = (eps_inf, d1, d2, float(f1_2))

    return mejor_params


def djordjevic_2t(
    f_hz: np.ndarray,
    f_anclas_hz: np.ndarray,
    dk_anclas: np.ndarray,
    df_anclas: np.ndarray,
    f1_1_hz: float = 1.0e3,
    f2_hz: float = 1.0e12,
) -> np.ndarray:
    """Modelo causal de Djordjevic-Sarkar de dos términos (Yong et al., 2020, ec. 41)."""
    eps_inf, d1, d2, f1_2 = ajustar_djordjevic_2t(
        f_anclas_hz, dk_anclas, df_anclas, f1_1_hz=f1_1_hz, f2_hz=f2_hz
    )
    w = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
    g1 = _termino_djordjevic(w, f1_1_hz, f2_hz)
    g2 = _termino_djordjevic(w, f1_2, f2_hz)
    return eps_inf + d1 * g1 + d2 * g2


def dielectrico_tabulado(
    f_hz: np.ndarray,
    f_anclas_hz: np.ndarray,
    dk_anclas: np.ndarray,
    df_anclas: np.ndarray,
) -> np.ndarray:
    """Interpolación PCHIP sobre anclas del fabricante; rampa lineal de Df hacia DC."""
    f = np.asarray(f_hz, dtype=float)
    f_a = np.asarray(f_anclas_hz, dtype=float)
    dk_a = np.asarray(dk_anclas, dtype=float)
    df_a = np.asarray(df_anclas, dtype=float)

    f_clip = np.clip(f, f_a[0], f_a[-1])
    dk_interp = PchipInterpolator(f_a, dk_a)(f_clip)
    df_interp = PchipInterpolator(f_a, df_a)(f_clip)

    debajo = f < f_a[0]
    if np.any(debajo):
        dk_interp[debajo] = dk_a[0]
        df_interp[debajo] = df_a[0] * np.maximum(f[debajo], 0.0) / f_a[0]

    return dk_interp * (1.0 - 1j * df_interp)


def evaluar_dielectrico(
    f_hz: np.ndarray,
    laminado: str | PerfilLaminado,
    modelo: str = "djordjevic_1t",
    delta_dk: float = 0.0,
    rel_df: float = 0.0,
) -> np.ndarray:
    """Evalúa eps_r(f) = eps'(f) - j*eps''(f) para el laminado y modelo indicados."""
    perfil = PERFILES_LAMINADO[laminado] if isinstance(laminado, str) else laminado
    escala_df = max(0.0, 1.0 + float(rel_df))

    if modelo == "djordjevic_1t":
        return djordjevic_1t(
            f_hz,
            dk_ancla=perfil.dk_ancla + delta_dk,
            df_ancla=perfil.df_ancla * escala_df,
            f_ancla_hz=perfil.f_ancla_ghz * 1e9,
        )
    if modelo == "djordjevic_2t":
        return djordjevic_2t(
            f_hz,
            f_anclas_hz=perfil.f_ghz * 1e9,
            dk_anclas=perfil.dk + delta_dk,
            df_anclas=perfil.df * escala_df,
        )
    if modelo == "tabulado":
        return dielectrico_tabulado(
            f_hz,
            f_anclas_hz=perfil.f_ghz * 1e9,
            dk_anclas=perfil.dk + delta_dk,
            df_anclas=perfil.df * escala_df,
        )
    raise ValueError(f"Modelo dieléctrico desconocido: '{modelo}'")


# ---------------------------------------------------------------------------
# Modelos de rugosidad superficial del cobre -> impedancia superficial Z_s(f)
# ---------------------------------------------------------------------------

def impedancia_superficial_lisa(f_hz: np.ndarray, sigma: float = SIGMA_CU) -> np.ndarray:
    """Impedancia superficial clásica de conductor liso Z_s0 = (1 + j) * R_s0 [Ohm]."""
    f = np.asarray(f_hz, dtype=float)
    rs0 = np.sqrt(np.pi * np.maximum(f, 0.0) * MU0 / sigma)
    return rs0 * (1.0 + 1.0j)


def factor_hammerstad(f_hz: np.ndarray, rq_um: float, sigma: float = SIGMA_CU) -> np.ndarray:
    """Factor de Hammerstad y Jensen (1980); satura asintóticamente en 2."""
    f = np.asarray(f_hz, dtype=float)
    if rq_um <= 0.0:
        return np.ones_like(f)
    delta = profundidad_piel(f, sigma)
    k = 1.0 + (2.0 / np.pi) * np.arctan(1.4 * (rq_um * 1e-6 / delta) ** 2)
    return np.where(f > 0.0, k, 1.0)


def factor_huray(f_hz: np.ndarray, rq_um: float, sigma: float = SIGMA_CU) -> np.ndarray:
    """Modelo Cannonball-Huray (14 esferas, r = 0.06 Rz, Rz = 2*sqrt(3)*Rq)."""
    f = np.asarray(f_hz, dtype=float)
    if rq_um <= 0.0:
        return np.ones_like(f)
    rz_um = rq_a_rz_triangular(rq_um)
    r_m = 0.06 * rz_um * 1e-6
    delta = profundidad_piel(f, sigma)
    ratio = delta / r_m
    asintota = 1.0 + 1.5 * 14.0 * 4.0 * np.pi / 36.0
    k = 1.0 + (asintota - 1.0) / (1.0 + ratio + 0.5 * ratio * ratio)
    return np.where(f > 0.0, k, 1.0)


def _tanch_complejo(z: np.ndarray) -> np.ndarray:
    """Calcula tanh(z)/z sin singularidad en |z|->0 ni desbordamiento en Re(z)>>1."""
    out = np.empty_like(z, dtype=complex)
    chico = np.abs(z) < 1e-4
    out[chico] = 1.0 - (z[chico] ** 2) / 3.0 + (2.0 / 15.0) * (z[chico] ** 4)
    grande = ~chico
    zg = z[grande]
    # Para Re(z) > 25, tanh(z) = 1.0 en doble precisión
    th = np.where(np.real(zg) > 25.0, 1.0 + 0.0j, np.tanh(zg))
    out[grande] = th / zg
    return out


def impedancia_superficial_gradiente(
    f_hz: np.ndarray,
    rq_um: float,
    sigma: float = SIGMA_CU,
    n_capas: int = 160,
    n_sigmas: float = 4.0,
) -> np.ndarray:
    """Modelo de gradiente con transición normal-CDF de conductividad (Gold 2019; Chen 2018).

    Integra la recurrencia exacta de impedancia de onda desde el cobre macizo en
    x_max = +n_sigmas * Rq hasta x_min = -n_sigmas * Rq y refiere la fase al plano
    medio x = 0 restando la reactancia inductiva de vacío j*w*mu0*|x_min|.
    """
    f = np.asarray(f_hz, dtype=float)
    zs0 = impedancia_superficial_lisa(f, sigma)
    if rq_um <= 0.0:
        return zs0

    rq_m = float(rq_um) * 1e-6
    x_min = -n_sigmas * rq_m
    x_max = +n_sigmas * rq_m
    bordes = np.linspace(x_min, x_max, n_capas + 1)
    dx = (x_max - x_min) / n_capas
    x_mid = 0.5 * (bordes[:-1] + bordes[1:])
    sigma_capa = sigma * 0.5 * (1.0 + erf(x_mid / (np.sqrt(2.0) * rq_m)))

    w = 2.0 * np.pi * np.maximum(f, 0.0)
    z_in = zs0.copy()
    jw_mu0 = 1j * w * MU0

    # Recurrencia vectorizada sobre todas las frecuencias desde la capa más interna hacia afuera
    for sig_k in sigma_capa[::-1]:
        admit = sig_k + 1j * w * EPS0
        gamma = np.sqrt(jw_mu0 * admit)
        tc = _tanch_complejo(gamma * dx)
        z_in = (z_in + jw_mu0 * dx * tc) / (1.0 + z_in * admit * dx * tc)

    z_grad = z_in - jw_mu0 * abs(x_min)
    z_grad[f <= 0.0] = 0.0 + 0.0j
    return z_grad


def evaluar_impedancia_superficial(
    f_hz: np.ndarray,
    modelo_rugosidad: str,
    rq_um: float,
    sigma: float = SIGMA_CU,
) -> np.ndarray:
    """Devuelve Z_s(f) = R_s(f) + j * X_s(f) [Ohm] para el modelo de rugosidad."""
    zs0 = impedancia_superficial_lisa(f_hz, sigma)
    if modelo_rugosidad in ("liso", "erd"):
        return zs0
    if modelo_rugosidad == "hammerstad":
        k = factor_hammerstad(f_hz, rq_um, sigma)
        return k * np.real(zs0) + 1j * np.imag(zs0)
    if modelo_rugosidad == "huray":
        k = factor_huray(f_hz, rq_um, sigma)
        return k * np.real(zs0) + 1j * np.imag(zs0)
    if modelo_rugosidad == "gradiente":
        return impedancia_superficial_gradiente(f_hz, rq_um, sigma)
    raise ValueError(f"Modelo de rugosidad desconocido: '{modelo_rugosidad}'")


def capacitancia_compleja_erd_analitica(
    eps_d: np.ndarray,
    c_vac_modo: float,
    factores_a_modo: dict[str, float],
    rq_um: float,
    erd_dk: float,
    erd_df: float,
    caras_erd: tuple[str, ...] = ("trace_top", "trace_bot", "gnd_top", "gnd_bot"),
) -> np.ndarray:
    """Perturbación analítica de frontera de primer orden para la capa ERD (Koledintseva 2015).

    En el modelo ERD, el conductor permanece liso y se añade una capa dieléctrica de
    espesor T_r = 2 * Rz = 4 * sqrt(3) * Rq con permitividad compleja eps_erd = erd_dk * (1 - j*erd_df)
    sobre las cuatro superficies horizontales laminadas del conductor. Por conservación de flujo normal D_n:
      1 / C_m(f) = 1 / (eps_d(f) * C_{m,0}) + (T_r * sum_i A_{i,m} / eps0) * (1/eps_erd - 1/eps_d(f)).
    """
    if rq_um <= 0.0:
        return eps_d * c_vac_modo
    tr_m = 2.0 * rq_a_rz_triangular(rq_um) * 1e-6
    eps_erd = erd_dk * (1.0 - 1j * erd_df)
    suma_a = sum(factores_a_modo[c] for c in caras_erd if c in factores_a_modo)
    inv_c = (1.0 / (eps_d * c_vac_modo)) + (tr_m * suma_a / EPS0) * (1.0 / eps_erd - 1.0 / eps_d)
    return 1.0 / inv_c
