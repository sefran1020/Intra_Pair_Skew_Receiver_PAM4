"""Verificación y corrección de causalidad y pasividad de parámetros S de 4 puertos.

Referencias: Triverio et al. (2008) para resolución temporal de causalidad y
Gustavsen (2010) / SVD espectral para pasividad.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DiagnosticoCausalidadPasividad:
    """Resumen cuantitativo de causalidad y pasividad de una matriz S(f)."""

    max_singular: float
    pasividad_ok: bool
    max_asimetria_reciprocidad: float
    energia_anticausal_rel: float
    error_kk_rel: float
    delta_t_resolucion_ps: float
    causalidad_ok: bool


def verificar_pasividad(s_4p: np.ndarray, tol: float = 1e-6) -> tuple[float, bool]:
    """Devuelve (max_valor_singular, pasividad_ok) mediante SVD por frecuencia."""
    sv = np.linalg.svd(np.asarray(s_4p, dtype=complex), compute_uv=False)
    max_sv = float(np.max(sv))
    return max_sv, bool(max_sv <= 1.0 + tol)


def _espectro_hermitiano_tiempo(f_hz: np.ndarray, h_f: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Construye la respuesta al impulso discreta con ventana coseno suavizada en f_max."""
    f = np.asarray(f_hz, dtype=float)
    h = np.asarray(h_f, dtype=complex)
    n_f = len(f)
    df = float(f[1] - f[0])
    # Ventana Tukey suave en el 10% superior de banda para aislar Gibbs de truncamiento
    win = np.ones(n_f, dtype=float)
    n_tap = max(8, int(round(0.10 * n_f)))
    idx_tap = np.arange(n_tap, dtype=float)
    win[n_f - n_tap :] = 0.5 * (1.0 + np.cos(np.pi * (idx_tap + 1.0) / n_tap))

    h_w = h * win
    n_time = 2 * (n_f - 1)
    h_t = np.fft.irfft(h_w, n=n_time)
    dt = 1.0 / (n_time * df)
    return h_t, h_w, dt, float(f[-1])


def verificar_causalidad(
    f_hz: np.ndarray,
    s_4p: np.ndarray,
    umbral_anti: float = 1e-4,
    umbral_kk: float = 0.05,
) -> tuple[float, float, float, bool]:
    """Evalúa causalidad por energía anticausal (beyond Triverio 2008 dt_res) y Kramers-Kronig.

    Devuelve ``(energia_anticausal_rel, error_kk_rel, delta_t_resolucion_ps, causalidad_ok)``.
    """
    f = np.asarray(f_hz, dtype=float)
    s = np.asarray(s_4p, dtype=complex)
    if f[0] != 0.0 or not np.allclose(np.diff(f), f[1] - f[0], rtol=1e-4):
        raise ValueError("verificar_causalidad requiere malla uniforme desde DC.")

    # Conversión directa Sdd21 = 0.5 * (S21 - S23 - S41 + S43) con puertos (1,2,3,4)=(P1+,P2+,P1-,P2-)
    sdd21 = 0.5 * (s[:, 1, 0] - s[:, 1, 2] - s[:, 3, 0] + s[:, 3, 2])
    h_t, h_w, dt, f_max = _espectro_hermitiano_tiempo(f, sdd21)
    n_time = len(h_t)

    # Resolución temporal por truncamiento de banda (Triverio 2008: delta_t ~ 3 / f_max)
    delta_t_res = 3.0 / f_max
    n_guard = int(np.ceil(delta_t_res / dt))
    # Región estrictamente anticausal en buffer circular: [n_time//2 .. n_time - n_guard)
    anti = h_t[n_time // 2 : max(n_time // 2, n_time - n_guard)]
    e_tot = float(np.sum(h_t**2))
    e_anti = float(np.sum(anti**2))
    e_rel = e_anti / max(e_tot, 1e-30)

    # Relación de dispersión Kramers-Kronig entre Re{H_w(f)} e Im{H_w(f)} (Triverio 2008)
    h_even = np.fft.irfft(h_w.real.astype(complex), n=n_time)
    h_causal_kk = np.zeros(n_time, dtype=float)
    h_causal_kk[0] = h_even[0]
    h_causal_kk[n_time // 2] = h_even[n_time // 2]
    h_causal_kk[1 : n_time // 2] = 2.0 * h_even[1 : n_time // 2]
    if n_guard > 0:
        idx_blur = np.arange(max(n_time // 2 + 1, n_time - n_guard), n_time)
        h_causal_kk[idx_blur] = h_t[idx_blur]
        h_causal_kk[n_time - idx_blur] = 2.0 * h_even[n_time - idx_blur] - h_t[idx_blur]
    im_kk = np.fft.rfft(h_causal_kk).imag
    kk_err = float(np.linalg.norm(h_w.imag - im_kk) / max(np.linalg.norm(h_w), 1e-30))

    causal_ok = (e_rel <= umbral_anti) and (kk_err <= umbral_kk)
    return float(e_rel), float(kk_err), float(delta_t_res * 1e12), bool(causal_ok)


def diagnosticar_s4p(f_hz: np.ndarray, s_4p: np.ndarray) -> DiagnosticoCausalidadPasividad:
    """Ejecuta diagnóstico completo de pasividad, reciprocidad y causalidad."""
    s = np.asarray(s_4p, dtype=complex)
    max_sv, pas_ok = verificar_pasividad(s)
    max_asym = float(np.max(np.abs(s - np.swapaxes(s, 1, 2))))
    e_anti, kk_err, dt_ps, caus_ok = verificar_causalidad(f_hz, s)
    return DiagnosticoCausalidadPasividad(
        max_singular=max_sv,
        pasividad_ok=pas_ok,
        max_asimetria_reciprocidad=max_asym,
        energia_anticausal_rel=e_anti,
        error_kk_rel=kk_err,
        delta_t_resolucion_ps=dt_ps,
        causalidad_ok=caus_ok,
    )


def imponer_causalidad_pasividad(f_hz: np.ndarray, s_4p: np.ndarray, sv_max: float = 1.0 - 1e-12) -> np.ndarray:
    """Impone reciprocidad, anula cola anticausal preservando DC y recorta valores singulares <= 1."""
    f = np.asarray(f_hz, dtype=float)
    s = np.asarray(s_4p, dtype=complex).copy()
    n_f = len(f)

    # 1. Reciprocidad exacta S = 0.5*(S + S^T)
    s = 0.5 * (s + np.swapaxes(s, 1, 2))
    s[0] = s[0].real  # DC puramente real

    # 2. Proyección causal en dominio del tiempo preservando el valor DC exacto
    n_time = 2 * (n_f - 1)
    dc_orig = s[0].copy()
    nyq_orig = s[-1].real.copy()
    for i in range(4):
        for j in range(i, 4):
            h_t = np.fft.irfft(s[:, i, j], n=n_time)
            # Anular muestras estrictamente anticausales [n_time//2 .. end)
            h_t[n_time // 2 :] = 0.0
            h_c = np.fft.rfft(h_t)
            h_c[0] = dc_orig[i, j].real
            h_c[-1] = nyq_orig[i, j]
            s[:, i, j] = h_c
            s[:, j, i] = h_c

    # 3. Proyección espectral de pasividad por SVD (Gustavsen 2010)
    u, sv, vh = np.linalg.svd(s, full_matrices=False)
    viol = np.any(sv > sv_max, axis=1)
    if np.any(viol):
        sv_clip = np.minimum(sv[viol], sv_max)
        s[viol] = np.einsum("fij,fj,fjk->fik", u[viol], sv_clip, vh[viol])
        s[viol] = 0.5 * (s[viol] + np.swapaxes(s[viol], 1, 2))
        s[0] = s[0].real

    return s
