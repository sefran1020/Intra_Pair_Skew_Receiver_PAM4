"""Propagación modal, extensión a 250 mm, exportación Touchstone .s4p y métrica PAM-4."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .fem2d import ResultadoFEM2D, resolver_capacitancia_compleja_erd_fem
from .malla import GeometriaStripline
from .materiales import (
    SIGMA_CU,
    evaluar_dielectrico,
    evaluar_impedancia_superficial,
    PERFILES_LAMINADO,
    PerfilLaminado,
    rq_a_rz_triangular,
)
from .receptor_pam4 import (
    ConfigReceptorPAM4,
    ResultadoReceptorPAM4,
    evaluar_receptor_referencia_pam4,
)


@dataclass(frozen=True)
class ResultadoLinea4P:
    """Parámetros S de 4 puertos y métricas modales de una línea de longitud L."""

    f_hz: np.ndarray
    s_4p: np.ndarray             # (Nf, 4, 4) complejo, orden puertos (1,2,3,4)
    sdd21: np.ndarray            # (Nf,)
    sdd11: np.ndarray            # (Nf,)
    scd21: np.ndarray            # (Nf,)
    scc21: np.ndarray            # (Nf,)
    gamma_dd: np.ndarray         # (Nf,)
    zc_dd: np.ndarray            # (Nf,)
    z0: float
    longitud_m: float
    max_valor_singular: float
    max_asim_reciprocidad: float


def _s_2puertos_uniforme(
    f_hz: np.ndarray,
    gamma: np.ndarray,
    zc: np.ndarray,
    longitud_m: float,
    r_dc_total_ohm: float,
    z_ref_ohm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula (S11, S21) de una línea uniforme de longitud L sin desbordamiento."""
    nf = len(f_hz)
    s11 = np.empty(nf, dtype=complex)
    s21 = np.empty(nf, dtype=complex)

    dc = f_hz <= 0.0
    ac = ~dc

    if np.any(dc):
        s11[dc] = r_dc_total_ohm / (r_dc_total_ohm + 2.0 * z_ref_ohm)
        s21[dc] = (2.0 * z_ref_ohm) / (r_dc_total_ohm + 2.0 * z_ref_ohm)

    if np.any(ac):
        g_l = gamma[ac] * longitud_m
        p = np.exp(-g_l)
        p2 = p * p
        zc_ac = zc[ac]
        refl = (zc_ac - z_ref_ohm) / (zc_ac + z_ref_ohm)
        denom = 1.0 - (refl * refl) * p2
        s11[ac] = refl * (1.0 - p2) / denom
        s21[ac] = (1.0 - refl * refl) * p / denom

    return s11, s21


def capacitancia_compleja_erd_fem_interpolada(
    geom: GeometriaStripline,
    eps_d: np.ndarray,
    rq_um: float,
    erd_dk: float,
    erd_df: float,
    c_dd_vac: float | None = None,
    c_cc_vac: float | None = None,
    nivel_malla: int = 4,
    grading: float = 2.8,
    n_anclas: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Evalúa C_dd(f) y C_cc(f) con capas ERD malladas en FEM 2D vía interpolación polinómica en r = eps_erd/eps_d."""
    eps_d_arr = np.asarray(eps_d, dtype=complex)
    if rq_um <= 0.0:
        if c_dd_vac is None or c_cc_vac is None:
            raise ValueError("c_dd_vac y c_cc_vac son requeridos cuando rq_um <= 0.")
        return eps_d_arr * c_dd_vac, eps_d_arr * c_cc_vac

    tr_m = 2.0 * rq_a_rz_triangular(rq_um) * 1e-6
    eps_erd = erd_dk * (1.0 - 1j * erd_df)
    r_all = eps_erd / eps_d_arr

    # Identificar valores distintos de r para evitar anclas repetidas cuando eps_d es constante por tramos
    clave_u = np.round(r_all.real, 10) + 1j * np.round(r_all.imag, 10)
    _, idx_u, inv_u = np.unique(clave_u, return_index=True, return_inverse=True)

    if len(idx_u) <= n_anclas:
        c_dd_u, c_cc_u = resolver_capacitancia_compleja_erd_fem(
            geom, eps_d_arr[idx_u], np.full(len(idx_u), eps_erd), tr_m, nivel_malla=nivel_malla, grading=grading
        )
        return c_dd_u[inv_u], c_cc_u[inv_u]

    # Ordenar los valores únicos por parte real e imaginaria y tomar n_anclas bien espaciadas
    orden_u = np.lexsort((r_all[idx_u].imag, r_all[idx_u].real))
    idx_ordenados = idx_u[orden_u]
    pos_anc = np.unique(np.linspace(0, len(idx_ordenados) - 1, n_anclas, dtype=int))
    idx_anc = idx_ordenados[pos_anc]

    eps_anc = eps_d_arr[idx_anc]
    c_dd_anc, c_cc_anc = resolver_capacitancia_compleja_erd_fem(
        geom, eps_anc, np.full_like(eps_anc, eps_erd), tr_m, nivel_malla=nivel_malla, grading=grading
    )
    r_anc = eps_erd / eps_anc
    r0 = np.mean(r_anc)
    r_escala = max(float(np.max(np.abs(r_anc - r0))), 1e-12)
    u_anc = (r_anc - r0) / r_escala
    u_all = (r_all - r0) / r_escala

    grado = min(3, len(idx_anc) - 1)
    coef_dd = np.polyfit(u_anc, c_dd_anc / eps_anc, grado)
    coef_cc = np.polyfit(u_anc, c_cc_anc / eps_anc, grado)
    c_dd_out = eps_d_arr * np.polyval(coef_dd, u_all)
    c_cc_out = eps_d_arr * np.polyval(coef_cc, u_all)
    return c_dd_out, c_cc_out


def simular_linea_250mm(
    res_fem: ResultadoFEM2D,
    f_hz: np.ndarray,
    laminado: str | PerfilLaminado = "megtron6",
    modelo_dielectrico: str = "djordjevic_1t",
    modelo_rugosidad: str = "huray",
    rq_um: float = 0.404,
    longitud_m: float = 0.250,
    skew_s: float = 0.0,
    delta_dk: float = 0.0,
    rel_df: float = 0.0,
    z0: float = 50.0,
    sigma_cu: float = SIGMA_CU,
    grading: float = 2.8,
) -> ResultadoLinea4P:
    """Combina la sección transversal 2D con modelos analíticos y extiende a L metros."""
    f = np.asarray(f_hz, dtype=float)
    w = 2.0 * np.pi * f
    geom = res_fem.geometria
    perfil = PERFILES_LAMINADO[laminado] if isinstance(laminado, str) else laminado

    # Dieléctrico complejo eps'(f) - j*eps''(f)
    eps_d = evaluar_dielectrico(
        f,
        laminado=perfil,
        modelo=modelo_dielectrico,
        delta_dk=delta_dk,
        rel_df=rel_df,
    )

    # Impedancia superficial Z_s(f)
    zs = evaluar_impedancia_superficial(f, modelo_rugosidad=modelo_rugosidad, rq_um=rq_um, sigma=sigma_cu)

    # Capacitancias modales complejas (incluye capa ERD por FEM 2D interpolado si corresponde)
    if modelo_rugosidad == "erd":
        erd_dk = perfil.erd_dk_mult * (perfil.dk_ancla + delta_dk)
        c_dd_c, c_cc_c = capacitancia_compleja_erd_fem_interpolada(
            geom=geom,
            eps_d=eps_d,
            rq_um=rq_um,
            erd_dk=erd_dk,
            erd_df=perfil.erd_df,
            c_dd_vac=res_fem.c_dd_vac,
            c_cc_vac=res_fem.c_cc_vac,
            nivel_malla=res_fem.nivel_malla,
            grading=grading,
        )
    else:
        c_dd_c = eps_d * res_fem.c_dd_vac
        c_cc_c = eps_d * res_fem.c_cc_vac

    # Factores geométricos totales por modo
    a_tot_dd = sum(res_fem.factores_a_dd.values())
    a_tot_cc = sum(res_fem.factores_a_cc.values())

    # Resistencia DC p.u.l. por modo
    area_pista = geom.w * geom.t
    area_gnd = geom.ancho_plano_gnd * geom.espesor_plano_gnd
    r_dc_dd = 2.0 / (sigma_cu * area_pista)
    r_dc_cc = 0.5 / (sigma_cu * area_pista) + 0.5 / (sigma_cu * area_gnd)

    # Impedancia serie y admitancia paralelo por modo
    r_ac_dd = a_tot_dd * np.real(zs)
    x_ac_dd = a_tot_dd * np.imag(zs)
    z_ser_dd = np.sqrt(r_dc_dd**2 + r_ac_dd**2) + 1j * (w * res_fem.l_ext_dd + x_ac_dd)
    y_par_dd = 1j * w * c_dd_c

    r_ac_cc = a_tot_cc * np.real(zs)
    x_ac_cc = a_tot_cc * np.imag(zs)
    z_ser_cc = np.sqrt(r_dc_cc**2 + r_ac_cc**2) + 1j * (w * res_fem.l_ext_cc + x_ac_cc)
    y_par_cc = 1j * w * c_cc_c

    gamma_dd = np.sqrt(z_ser_dd * y_par_dd)
    gamma_cc = np.sqrt(z_ser_cc * y_par_cc)

    zc_dd = np.empty_like(gamma_dd)
    zc_cc = np.empty_like(gamma_cc)
    ac = f > 0.0
    zc_dd[ac] = np.sqrt(z_ser_dd[ac] / y_par_dd[ac])
    zc_cc[ac] = np.sqrt(z_ser_cc[ac] / y_par_cc[ac])
    zc_dd[~ac] = np.inf + 0.0j
    zc_cc[~ac] = np.inf + 0.0j

    s11_dd, s21_dd = _s_2puertos_uniforme(
        f, gamma_dd, zc_dd, longitud_m, r_dc_dd * longitud_m, 2.0 * z0
    )
    s11_cc, s21_cc = _s_2puertos_uniforme(
        f, gamma_cc, zc_cc, longitud_m, r_dc_cc * longitud_m, 0.5 * z0
    )

    # Ensamblaje de 4 puertos single-ended: pista 1 = (1->2), pista 2 = (3->4)
    s11 = 0.5 * (s11_cc + s11_dd)
    s21 = 0.5 * (s21_cc + s21_dd)
    s31 = 0.5 * (s11_cc - s11_dd)
    s41 = 0.5 * (s21_cc - s21_dd)

    nf = len(f)
    s4 = np.empty((nf, 4, 4), dtype=complex)
    s4[:, 0, 0] = s4[:, 1, 1] = s4[:, 2, 2] = s4[:, 3, 3] = s11
    s4[:, 1, 0] = s4[:, 0, 1] = s4[:, 3, 2] = s4[:, 2, 3] = s21
    s4[:, 2, 0] = s4[:, 0, 2] = s4[:, 3, 1] = s4[:, 1, 3] = s31
    s4[:, 3, 0] = s4[:, 0, 3] = s4[:, 1, 2] = s4[:, 2, 1] = s41

    # Aplicar desfase entre pistas (retardo adicional en puerto 4): S' = D S D
    if skew_s != 0.0:
        fase_skew = np.exp(-1j * w * float(skew_s))
        s4[:, 3, :] *= fase_skew[:, None]
        s4[:, :, 3] *= fase_skew[:, None]

    # Parámetros de modo mixto: entrada (1,3), salida (2,4)
    sdd11 = 0.5 * (s4[:, 0, 0] - s4[:, 0, 2] - s4[:, 2, 0] + s4[:, 2, 2])
    sdd21 = 0.5 * (s4[:, 1, 0] - s4[:, 1, 2] - s4[:, 3, 0] + s4[:, 3, 2])
    scd21 = 0.5 * (s4[:, 1, 0] - s4[:, 1, 2] + s4[:, 3, 0] - s4[:, 3, 2])
    scc21 = 0.5 * (s4[:, 1, 0] + s4[:, 1, 2] + s4[:, 3, 0] + s4[:, 3, 2])

    # Auditoría de pasividad y reciprocidad
    svs = np.linalg.svd(s4, compute_uv=False)
    max_sv = float(np.max(svs))
    max_rec = float(np.max(np.abs(s4 - np.transpose(s4, (0, 2, 1)))))

    return ResultadoLinea4P(
        f_hz=f,
        s_4p=s4,
        sdd21=sdd21,
        sdd11=sdd11,
        scd21=scd21,
        scc21=scc21,
        gamma_dd=gamma_dd,
        zc_dd=zc_dd,
        z0=z0,
        longitud_m=longitud_m,
        max_valor_singular=max_sv,
        max_asim_reciprocidad=max_rec,
    )


def exportar_s4p(
    ruta: str | Path,
    f_hz: np.ndarray,
    s_4p: np.ndarray,
    z0: float = 50.0,
    comentario: str | None = None,
) -> Path:
    """Escribe un archivo Touchstone 1.0 de 4 puertos en formato GHz S RI R 50."""
    ruta_p = Path(ruta)
    ruta_p.parent.mkdir(parents=True, exist_ok=True)
    lineas = [f"# GHz S RI R {z0:g}"]
    if comentario:
        lineas.append(f"! {comentario}")
    for fk, mat in zip(f_hz, s_4p):
        f_ghz = fk / 1e9
        for fila in range(4):
            pref = f"{f_ghz:.12e}" if fila == 0 else " " * 18
            pares = " ".join(f"{mat[fila, col].real: .8e} {mat[fila, col].imag: .8e}" for col in range(4))
            lineas.append(f"{pref} {pares}")
    ruta_p.write_text("\n".join(lineas) + "\n", encoding="ascii")
    return ruta_p


def ojo_estadistico_pam4(
    f_hz: np.ndarray,
    sdd21: np.ndarray,
    fb_hz: float = 53.125e9,
    v_pp_mv: float | None = None,
    sigma_ruido_mv: float | None = None,
    ber_objetivo: float = 1e-4,
    ffe_taps: tuple[float, ...] | None = None,
    ffe_cursor_idx: int | None = None,
    ctle_dc_db: float | None = None,
    n_sps: int | None = None,
    tr_ui: float | None = None,
    cfg: ConfigReceptorPAM4 | None = None,
) -> float:
    """Calcula la altura de ojo estadístico PAM-4 en mV (con signo, peor de los 3 subojos).

    Por defecto utiliza el receptor de referencia IEEE 802.3ck (Anexo 93A,
    ``ConfigReceptorPAM4`` con ``DER_0 = 1e-4``, CTLE 2 etapas, TX FFE 5 taps y
    DFE fijo de 12 taps). Si se especifican parámetros explícitos de ecualizador fijo
    (``ffe_taps``, ``ctle_dc_db``, etc.), ejecuta el modo analítico fijo para
    verificaciones cerradas.
    """
    modo_fijo = any(
        x is not None
        for x in (v_pp_mv, sigma_ruido_mv, ffe_taps, ffe_cursor_idx, ctle_dc_db, n_sps, tr_ui)
    )
    if not modo_fijo:
        if cfg is None:
            cfg = ConfigReceptorPAM4(fb_hz=fb_hz, der0=ber_objetivo)
        return evaluar_receptor_referencia_pam4(f_hz, sdd21, cfg=cfg).eh_mv

    v_pp_mv_val = 1000.0 if v_pp_mv is None else float(v_pp_mv)
    sigma_ruido_mv_val = 1.0 if sigma_ruido_mv is None else float(sigma_ruido_mv)
    ffe_taps_val = (-0.05, 0.72, -0.23) if ffe_taps is None else ffe_taps
    ffe_cursor_val = 1 if ffe_cursor_idx is None else int(ffe_cursor_idx)
    ctle_dc_val = -8.0 if ctle_dc_db is None else float(ctle_dc_db)
    n_sps_val = 16 if n_sps is None else int(n_sps)
    tr_ui_val = 0.25 if tr_ui is None else float(tr_ui)

    f = np.asarray(f_hz, dtype=float)
    df = f[1] - f[0]
    if not np.allclose(np.diff(f), df, rtol=1e-5) or f[0] != 0.0:
        raise ValueError("ojo_estadistico_pam4 requiere malla uniforme desde DC (f[0]=0).")

    t_ui = 1.0 / fb_hz
    dt = t_ui / n_sps_val
    f_nyq_fft = 0.5 / dt
    n_fft_half = int(round(f_nyq_fft / df)) + 1
    f_fft = np.arange(n_fft_half) * df
    n_time = 2 * (n_fft_half - 1)

    # Interpolar Sdd21 sobre la banda FFT si f_max < f_nyq_fft (extensión suave atenuada)
    h_chan = np.zeros(n_fft_half, dtype=complex)
    n_comun = min(len(f), n_fft_half)
    h_chan[:n_comun] = sdd21[:n_comun]
    if n_fft_half > len(f):
        f_extra = f_fft[len(f):]
        f_cut = f[-1]
        ancho = max(f_cut * 0.25, 5e9)
        taper = np.where(
            f_extra < f_cut + ancho,
            0.5 * (1.0 + np.cos(np.pi * (f_extra - f_cut) / ancho)),
            0.0,
        )
        phase_slope = np.angle(sdd21[-1] / sdd21[-2]) / df if len(f) >= 2 else 0.0
        extra_phase = np.angle(sdd21[-1]) + phase_slope * (f_extra - f_cut)
        h_chan[len(f):] = np.abs(sdd21[-1]) * taper * np.exp(1j * extra_phase)

    # Pulso rectangular discreto exacto de 1 UI (evita sobreimpulso de Gibbs en canal ideal)
    pulso_t = np.zeros(n_time, dtype=float)
    pulso_t[:n_sps_val] = 1.0
    p_rect = np.fft.rfft(pulso_t)

    w_fft = 2.0 * np.pi * f_fft
    if tr_ui_val > 0.0:
        sigma_t = tr_ui_val * t_ui / 2.563  # tr 20-80% ~ tr_ui * T_ui
        p_gauss = np.exp(-0.5 * (w_fft * sigma_t) ** 2)
    else:
        p_gauss = 1.0

    # CTLE de referencia fijo (1 cero, 2 polos) con ganancia DC en dB (0 dB = bypass)
    if ctle_dc_val != 0.0:
        g_dc = 10.0 ** (ctle_dc_val / 20.0)
        fz = 0.15 * fb_hz
        fp1 = fz / g_dc
        fp2 = 0.85 * fb_hz
        s_j = 1j * f_fft
        h_ctle = g_dc * (1.0 + s_j / fz) / ((1.0 + s_j / fp1) * (1.0 + s_j / fp2))
    else:
        h_ctle = 1.0

    # FFE discreto normalizado en amplitud pico
    taps = np.asarray(ffe_taps_val, dtype=float)
    taps = taps / np.sum(np.abs(taps))
    h_ffe = np.zeros(n_fft_half, dtype=complex)
    for k, c_k in enumerate(taps):
        h_ffe += c_k * np.exp(-1j * w_fft * (k - ffe_cursor_val) * t_ui)

    # SBR en mV (pico diferencial v_pp_mv / 2 para niveles {-1, -1/3, +1/3, +1})
    spec_sbr = h_chan * p_rect * p_gauss * h_ctle * h_ffe
    sbr = np.fft.irfft(spec_sbr, n=n_time) * (v_pp_mv_val * 0.5)
    idx_pico = int(np.argmax(sbr[: n_time // 2]))

    # Barrer fase dentro de +-0.5 UI alrededor del pico para maximizar el ojo mínimo
    # Rejilla fina de PDF en mV
    lim_mv = v_pp_mv_val * 0.8
    dv = 0.25  # paso de 0.25 mV
    eje_v = np.arange(-lim_mv, lim_mv + 0.5 * dv, dv)
    n_grid = len(eje_v)
    df_v = np.fft.rfftfreq(n_grid, d=dv)
    # Ruido gaussiano en espacio característico
    cf_ruido = np.exp(-2.0 * (np.pi * df_v * sigma_ruido_mv_val) ** 2)

    mejor_eh = -np.inf
    for offset in range(-n_sps_val // 2, n_sps_val // 2 + 1):
        fase = idx_pico + offset
        # Muestras de pulso cada 1 UI desde cursor - 25 UI hasta cursor + 80 UI
        indices = fase + np.arange(-25, 81) * n_sps_val
        indices = indices[(indices >= 0) & (indices < n_time // 2)]
        muestras = sbr[indices]
        pos_cursor = int(np.argmax(muestras))
        h0 = float(muestras[pos_cursor])
        isi = np.delete(muestras, pos_cursor)
        isi = isi[np.abs(isi) > 1e-3]

        # Función característica de la ISI: prod_k (1/4) sum_{a in {-1,-1/3,1/3,1}} exp(-j 2 pi f a h_k)
        # Usar cosenos reales por simetría PAM-4: 0.5*(cos(2 pi f h_k) + cos(2 pi f h_k / 3))
        arg = (2.0 * np.pi) * np.outer(df_v, isi)
        cf_isi = np.prod(0.5 * (np.cos(arg) + np.cos(arg / 3.0)), axis=1)
        cf_tot = cf_isi * cf_ruido

        pdf_cond = np.fft.irfft(cf_tot, n=n_grid)
        pdf_cond = np.fft.fftshift(np.maximum(pdf_cond, 0.0))
        area = float(np.sum(pdf_cond))
        if area <= 0.0:
            continue
        pdf_cond /= area
        cdf = np.cumsum(pdf_cond)
        # Cuantiles de cola simétricos al nivel BER/2 por borde
        p_cola = 0.5 * ber_objetivo
        q_low = float(np.interp(p_cola, cdf, eje_v))
        q_high = float(np.interp(1.0 - p_cola, cdf, eje_v))
        semi_ancho_isi = 0.5 * (q_high - q_low)

        # Para niveles {-1, -1/3, 1/3, 1}*h0, la separación entre centros adyacentes es (2/3)*h0
        eh = (2.0 / 3.0) * h0 - 2.0 * semi_ancho_isi
        if eh > mejor_eh:
            mejor_eh = eh

    return float(mejor_eh)
