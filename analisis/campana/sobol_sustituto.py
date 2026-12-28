"""Modelos sustitutos (GP anisotrópico / PCE cúbico) e índices de sensibilidad de Sobol."""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.stats import qmc
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


@dataclass(frozen=True)
class ResultadoSobolSustituto:
    """Resumen del ajuste sustituto, validación Q^2 e índices de Sobol con IC 95 %."""

    nombre_metrica: str
    nombres_variables: tuple[str, ...]
    modelo_elegido: str
    q2_validacion: float
    rmse_validacion: float
    n_train: int
    n_val: int
    s1: dict[str, float]
    s1_ic95: dict[str, tuple[float, float]]
    st: dict[str, float]
    st_ic95: dict[str, tuple[float, float]]
    mc_p5: float
    mc_p50: float
    mc_p95: float


def calcular_q2(y_real: np.ndarray, y_pred: np.ndarray) -> float:
    """Coeficiente predictivo Q^2 en muestras independientes."""
    yr = np.asarray(y_real, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    ss_res = float(np.sum((yr - yp) ** 2))
    ss_tot = float(np.sum((yr - np.mean(yr)) ** 2))
    if ss_tot <= 1e-30:
        return 1.0 if ss_res <= 1e-24 else 0.0
    return 1.0 - ss_res / ss_tot


def generar_muestras_lhs(n: int, dim: int, seed: int) -> np.ndarray:
    """Genera N puntos LHS optimizados en [0, 1]^dim con semilla fija."""
    sampler = qmc.LatinHypercube(d=dim, seed=seed, optimization="random-cd")
    return sampler.random(n=n)


def ajustar_mejor_sustituto(
    u_train: np.ndarray,
    y_train: np.ndarray,
    u_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 2026,
) -> tuple[object, str, float, float]:
    """Entrena GP Matérn-5/2 ARD, Matérn-3/2 ARD y PCE grado 3, y elige el mayor Q^2."""
    d = u_train.shape[1]
    y_std = max(float(np.std(y_train)), 1e-6)
    candidatos: list[tuple[str, object]] = [
        (
            "GP_Matern52_ARD",
            make_pipeline(
                StandardScaler(),
                GaussianProcessRegressor(
                    kernel=ConstantKernel(1.0, (1e-3, 1e3))
                    * Matern(length_scale=np.ones(d), length_scale_bounds=(0.05, 50.0), nu=2.5)
                    + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e-1)),
                    normalize_y=True,
                    n_restarts_optimizer=4,
                    random_state=seed,
                ),
            ),
        ),
        (
            "GP_Matern32_ARD",
            make_pipeline(
                StandardScaler(),
                GaussianProcessRegressor(
                    kernel=ConstantKernel(1.0, (1e-3, 1e3))
                    * Matern(length_scale=np.ones(d), length_scale_bounds=(0.05, 50.0), nu=1.5)
                    + WhiteKernel(noise_level=1e-5, noise_level_bounds=(1e-10, 1e-1)),
                    normalize_y=True,
                    n_restarts_optimizer=4,
                    random_state=seed + 1,
                ),
            ),
        ),
        (
            "PCE_Grado3_Ridge",
            make_pipeline(
                StandardScaler(),
                PolynomialFeatures(degree=3, include_bias=False),
                RidgeCV(alphas=np.logspace(-6, 3, 25)),
            ),
        ),
        (
            "PCE_Grado2_Ridge",
            make_pipeline(
                StandardScaler(),
                PolynomialFeatures(degree=2, include_bias=False),
                RidgeCV(alphas=np.logspace(-6, 3, 25)),
            ),
        ),
    ]

    mejor_q2 = -np.inf
    mejor = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for nombre, pipe in candidatos:
            pipe.fit(u_train, y_train)
            pred = pipe.predict(u_val)
            q2 = calcular_q2(y_val, pred)
            rmse = float(np.sqrt(np.mean((y_val - pred) ** 2)))
            if q2 > mejor_q2:
                mejor_q2 = q2
                mejor = (pipe, nombre, float(q2), rmse)
    assert mejor is not None
    _ = y_std
    return mejor


def estimar_sobol_saltelli(
    modelo: object,
    transformar_fn,
    nombres_variables: tuple[str, ...],
    nombre_metrica: str,
    modelo_nombre: str,
    q2_val: float,
    rmse_val: float,
    n_train: int,
    n_val: int,
    n_base: int = 32768,
    n_boot: int = 500,
    seed: int = 2026,
) -> ResultadoSobolSustituto:
    """Calcula índices S_i y S_Ti (estimador Jansen) con IC 95 % por bootstrap."""
    d = len(nombres_variables)
    sobol_gen = qmc.Sobol(d=2 * d, scramble=True, seed=seed)
    m_pow = int(np.ceil(np.log2(n_base)))
    ab_u = sobol_gen.random_base2(m=m_pow)
    n_eff = ab_u.shape[0]
    a_u = ab_u[:, :d]
    b_u = ab_u[:, d:]

    y_a = np.asarray(modelo.predict(transformar_fn(a_u)), dtype=float)
    y_b = np.asarray(modelo.predict(transformar_fn(b_u)), dtype=float)

    y_ab = np.empty((d, n_eff), dtype=float)
    for j in range(d):
        ab_j_u = a_u.copy()
        ab_j_u[:, j] = b_u[:, j]
        y_ab[j] = np.asarray(modelo.predict(transformar_fn(ab_j_u)), dtype=float)

    # Estimadores de Jansen (varianza y términos elementales por fila)
    term_s1 = (y_b - y_ab) ** 2  # (d, n_eff) -> S1 = 1 - E[term_s1] / (2*Var)
    term_st = (y_a - y_ab) ** 2  # (d, n_eff) -> ST = E[term_st] / (2*Var)

    y_all = np.concatenate([y_a, y_b])
    var_y = float(np.var(y_all, ddof=1))
    if var_y <= 1e-30:
        var_y = 1e-30

    s1_pt = {
        nom: float(1.0 - 0.5 * np.mean(term_s1[j]) / var_y)
        for j, nom in enumerate(nombres_variables)
    }
    st_pt = {
        nom: float(0.5 * np.mean(term_st[j]) / var_y)
        for j, nom in enumerate(nombres_variables)
    }

    # Bootstrap por bloques de filas (n_boot réplicas)
    rng = np.random.default_rng(seed + 101)
    s1_boot = np.empty((d, n_boot), dtype=float)
    st_boot = np.empty((d, n_boot), dtype=float)
    for b_idx in range(n_boot):
        idx = rng.integers(0, n_eff, size=n_eff)
        vb = float(np.var(np.concatenate([y_a[idx], y_b[idx]]), ddof=1))
        vb = max(vb, 1e-30)
        for j in range(d):
            s1_boot[j, b_idx] = 1.0 - 0.5 * float(np.mean(term_s1[j, idx])) / vb
            st_boot[j, b_idx] = 0.5 * float(np.mean(term_st[j, idx])) / vb

    s1_ic = {
        nom: (float(np.percentile(s1_boot[j], 2.5)), float(np.percentile(s1_boot[j], 97.5)))
        for j, nom in enumerate(nombres_variables)
    }
    st_ic = {
        nom: (float(np.percentile(st_boot[j], 2.5)), float(np.percentile(st_boot[j], 97.5)))
        for j, nom in enumerate(nombres_variables)
    }

    p5, p50, p95 = (float(x) for x in np.percentile(y_all, [5.0, 50.0, 95.0]))
    return ResultadoSobolSustituto(
        nombre_metrica=nombre_metrica,
        nombres_variables=nombres_variables,
        modelo_elegido=modelo_nombre,
        q2_validacion=q2_val,
        rmse_validacion=rmse_val,
        n_train=n_train,
        n_val=n_val,
        s1=s1_pt,
        s1_ic95=s1_ic,
        st=st_pt,
        st_ic95=st_ic,
        mc_p5=p5,
        mc_p50=p50,
        mc_p95=p95,
    )
