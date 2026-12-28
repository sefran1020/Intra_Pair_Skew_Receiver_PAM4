"""Receptor de referencia IEEE 802.3ck (Anexo 93A) para ojo estadístico PAM-4.

Implementa únicamente el canal pasivo (sin paquete TX/RX) con la parametrización
oficial de `config_KR_d3p1.xlsx` (100GBASE-KR, 53,125 GBd, DER_0 = 1e-4):
- Filtro gaussiano de transición TX H_t (ec. 93A-46, T_r = 7,5 ps)
- Filtro Butterworth RX de 4.º orden H_r (ec. 93A-20, f_r = 0,75 * f_b)
- CTLE de 2 etapas (CL120d: g_DC en [-20, 0] dB, g_DC_HP en [-6, 0] dB)
- TX FFE de 5 taps c(-3..1) con restricción c(0) >= 0,54
- DFE fijo de 12 taps sin floating taps (N_bg = 0)
- Recorte y FOM por SNR total (ISI residual, jitter RJ+DD, ruido eta_0 y SNR_TX)
- Altura de ojo estadística con signo EH = 2000 * (A_s - A_ni) en mV (peor de 3 subojos)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erfcinv

_DFE_BMAX_KR = (0.85, 0.30, 0.20, 0.20, 0.20, 0.20, 0.20, 0.10, 0.10, 0.10, 0.10, 0.10)
_DFE_BMIN_KR = (0.30, 0.05, -0.03, -0.03, -0.03, -0.03, -0.03, -0.03, -0.03, -0.03, -0.03, -0.03)


@dataclass(frozen=True)
class ConfigReceptorPAM4:
    """Configuración del receptor de referencia PAM-4 (IEEE 802.3ck KR d3.1)."""

    fb_hz: float = 53.125e9
    levels: int = 4
    der0: float = 1e-4
    m_sps: int = 32
    a_v: float = 0.413
    r_lm: float = 0.95
    t_r_s: float = 7.5e-12
    f_r_rel: float = 0.75
    usar_butterworth: bool = True
    usar_ctle: bool = True
    usar_tx_ffe: bool = True
    usar_dfe: bool = True
    # CTLE CL120d
    g_dc_db_vals: tuple[float, ...] = tuple(float(x) for x in range(-20, 1))
    g_dc_hp_db_vals: tuple[float, ...] = tuple(float(x) for x in range(-6, 1))
    f_z_hz: float = 21.25e9
    f_p1_hz: float = 21.25e9
    f_p2_hz: float = 53.125e9
    f_hp_pz_hz: float = 0.664062e9
    # TX FFE 5-tap: c(-3), c(-2), c(-1), c(0), c(1)
    cm3_vals: tuple[float, ...] = (-0.06, -0.04, -0.02, 0.0)
    cm2_vals: tuple[float, ...] = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12)
    cm1_vals: tuple[float, ...] = tuple(round(-0.34 + 0.02 * k, 4) for k in range(18))
    cp1_vals: tuple[float, ...] = tuple(round(-0.20 + 0.02 * k, 4) for k in range(11))
    c0_min: float = 0.54
    # DFE fijo 12 taps (N_bg = 0)
    b_max: tuple[float, ...] = _DFE_BMAX_KR
    b_min: tuple[float, ...] = _DFE_BMIN_KR
    # Ruido y jitter (Anexo 93A)
    eta_0: float = 8.2e-9  # V^2/GHz
    snr_tx_db: float = 33.0
    sigma_rj_ui: float = 0.01
    a_dd_ui: float = 0.02
    # Ventana de muestreo alrededor del cursor
    pre_ui: int = 25
    post_ui: int = 80
    cdr: str = "MM"


@dataclass(frozen=True)
class ResultadoReceptorPAM4:
    """Resultado completo de la evaluación del receptor de referencia PAM-4."""

    eh_mv: float
    a_s_mv: float
    a_ni_mv: float
    com_canal_db: float
    fom_db: float
    cursor_idx: int
    g_dc_db: float
    g_dc_hp_db: float
    tx_ffe: tuple[float, float, float, float, float]
    dfe_taps: tuple[float, ...]
    sigma_isi_mv: float
    sigma_j_mv: float
    sigma_n_mv: float
    sigma_tx_mv: float


def _extrapolar_sdd21(
    f_hz: np.ndarray,
    sdd21: np.ndarray,
    f_fft: np.ndarray,
    df: float,
) -> np.ndarray:
    """Extiende Sdd21 uniformemente hasta f_nyq manteniendo magnitud pasiva y retardo de grupo."""
    n_fft_half = len(f_fft)
    h_chan = np.zeros(n_fft_half, dtype=complex)
    n_comun = min(len(f_hz), n_fft_half)
    h_chan[:n_comun] = sdd21[:n_comun]
    if n_fft_half <= len(f_hz):
        return h_chan

    f_extra = f_fft[len(f_hz):]
    f_cut = float(f_hz[-1])
    z_last = complex(sdd21[-1])
    mag_last = abs(z_last)
    if len(f_hz) >= 2:
        z_prev = complex(sdd21[-2])
        mag_prev = abs(z_prev)
        phase_step = float(np.angle(z_last * np.conj(z_prev)))
        phase_slope = phase_step / df
        if mag_last > 1e-12 and mag_prev > mag_last:
            alpha = -np.log(mag_last / mag_prev) / df
        else:
            alpha = 0.0
    else:
        phase_slope = 0.0
        alpha = 0.0

    mag_extra = mag_last * np.exp(-alpha * (f_extra - f_cut))
    phase_extra = float(np.angle(z_last)) + phase_slope * (f_extra - f_cut)
    h_chan[len(f_hz):] = mag_extra * np.exp(1j * phase_extra)
    return h_chan


def _construir_matriz_txffe(cfg: ConfigReceptorPAM4) -> np.ndarray:
    """Construye la matriz (N_ffe, 5) de combinaciones válidas [c(-3), c(-2), c(-1), c(0), c(1)]."""
    if not cfg.usar_tx_ffe:
        return np.array([[0.0, 0.0, 0.0, 1.0, 0.0]], dtype=float)
    cm3 = np.asarray(cfg.cm3_vals, dtype=float)
    cm2 = np.asarray(cfg.cm2_vals, dtype=float)
    cm1 = np.asarray(cfg.cm1_vals, dtype=float)
    cp1 = np.asarray(cfg.cp1_vals, dtype=float)
    g = np.meshgrid(cm3, cm2, cm1, cp1, indexing="ij")
    c_m3 = g[0].ravel()
    c_m2 = g[1].ravel()
    c_m1 = g[2].ravel()
    c_p1 = g[3].ravel()
    c_0 = 1.0 - (np.abs(c_m3) + np.abs(c_m2) + np.abs(c_m1) + np.abs(c_p1))
    valido = c_0 >= (cfg.c0_min - 1e-12)
    return np.column_stack([c_m3[valido], c_m2[valido], c_m1[valido], c_0[valido], c_p1[valido]])


def _a_ni_desde_pdf(
    residual_isi_v: np.ndarray,
    a_dd_hj_v: np.ndarray,
    sigma_g_v: float,
    levels: int,
    der0: float,
    a_s_v: float,
) -> float:
    """Calcula la amplitud combinada de ruido e interferencia A_ni (V) al nivel de cola DER_0."""
    # Combinar vectores de interferencia discreta PAM-4 (ec. 93A-39 y 93A-43/44)
    terminos = np.concatenate([np.abs(residual_isi_v), np.abs(a_dd_hj_v)])
    terminos = terminos[terminos > 1e-9]

    if terminos.size == 0 and sigma_g_v <= 0.0:
        return 0.0
    if terminos.size == 0:
        q_val = float(np.sqrt(2.0) * erfcinv(2.0 * der0))
        return q_val * sigma_g_v

    # Cota máxima de excursión para evitar solapamiento circular en FFT
    q_max = max(float(np.sqrt(2.0) * erfcinv(2.0 * der0)) + 2.5, 6.5)
    punta_v = float(np.sum(terminos)) + q_max * sigma_g_v
    lim_v = max(punta_v * 1.15, abs(a_s_v) * 1.5, 0.02)

    dv_obj = max(min(abs(a_s_v) / 800.0 if abs(a_s_v) > 1e-4 else 2.5e-5, 2.5e-5), 5e-6)
    n_grid = int(np.ceil(2.0 * lim_v / dv_obj))
    if n_grid % 2 == 0:
        n_grid += 1
    # Redondear a tamaño suave mínimo 4097
    n_grid = max(n_grid, 4097)
    dv = (2.0 * lim_v) / (n_grid - 1)
    eje_v = np.linspace(-lim_v, lim_v, n_grid)
    df_v = np.fft.rfftfreq(n_grid, d=dv)

    # Descartar términos sub-resolución acumulando varianza residual (seguro y exacto)
    umbral = 0.25 * dv
    terminos_fft = terminos[terminos > umbral]
    var_sub = 0.0
    if np.any(terminos <= umbral):
        sigma_x = np.sqrt((levels**2 - 1) / (3.0 * (levels - 1) ** 2))
        var_sub = float(np.sum((sigma_x * terminos[terminos <= umbral]) ** 2))
    sigma_tot_g = float(np.hypot(sigma_g_v, np.sqrt(var_sub)))

    # Función característica exacta para niveles PAM-4 equiprobables {-1, -1/3, +1/3, +1}
    if terminos_fft.size > 0:
        arg = (2.0 * np.pi) * np.outer(df_v, terminos_fft)
        if levels == 4:
            cf_discrete = np.prod(0.5 * (np.cos(arg) + np.cos(arg / 3.0)), axis=1)
        else:
            vals = 2.0 * np.arange(levels) / (levels - 1) - 1.0
            cf_discrete = np.prod(np.mean(np.cos(arg[..., None] * vals), axis=2), axis=1)
    else:
        cf_discrete = np.ones_like(df_v)

    cf_gauss = np.exp(-2.0 * (np.pi * df_v * sigma_tot_g) ** 2)
    cf_tot = cf_discrete * cf_gauss

    pdf = np.fft.irfft(cf_tot, n=n_grid)
    pdf = np.fft.fftshift(np.maximum(pdf, 0.0))
    suma = float(np.sum(pdf))
    if suma <= 0.0:
        return punta_v
    pdf /= suma
    cdf = np.cumsum(pdf)

    # Convención exacta de COM 3.70 (línea 477): primera muestra con CDF > DER_0
    idx = int(np.searchsorted(cdf, der0, side="right"))
    idx = min(max(idx, 0), n_grid - 1)
    return float(abs(eje_v[idx]))


def evaluar_receptor_referencia_pam4(
    f_hz: np.ndarray,
    sdd21: np.ndarray,
    cfg: ConfigReceptorPAM4 | None = None,
) -> ResultadoReceptorPAM4:
    """Evalúa el receptor de referencia IEEE 802.3ck sobre Sdd21(f) de canal pasivo.

    Optimiza FOM = 20*log10(A_s / total_noise_rms) sobre la rejilla completa de
    CTLE (21 x 7 = 147) y TX FFE (5 taps con c(0) >= 0,54), aplicando DFE fijo
    de 12 taps y evaluando la apertura PAM-4 al objetivo DER_0 = 1e-4.
    """
    if cfg is None:
        cfg = ConfigReceptorPAM4()

    f = np.asarray(f_hz, dtype=float)
    s21 = np.asarray(sdd21, dtype=complex)
    if f.ndim != 1 or len(f) < 2 or f[0] != 0.0:
        raise ValueError("evaluar_receptor_referencia_pam4 requiere malla uniforme desde DC (f[0]=0).")
    df = float(f[1] - f[0])
    if not np.allclose(np.diff(f), df, rtol=1e-4):
        raise ValueError("evaluar_receptor_referencia_pam4 requiere paso de frecuencia uniforme.")

    # Submuestrear frecuencias si df < 50 MHz (conserva ventana >= 530 UI = 10 ns)
    if df < 49.9e6:
        stride = max(1, int(round(50.0e6 / df)))
        if stride > 1 and np.isclose(f[stride] - f[0], stride * df, rtol=1e-4):
            f = f[::stride]
            s21 = s21[::stride]
            df = float(f[1] - f[0])

    m_sps = int(cfg.m_sps)
    t_ui = 1.0 / cfg.fb_hz
    dt = t_ui / m_sps
    f_nyq = 0.5 / dt
    n_fft_half = int(round(f_nyq / df)) + 1
    n_time = 2 * (n_fft_half - 1)

    # Garantizar margen suficiente para evitar solapamiento temporal
    pre_pad_ui = 45
    min_ui_total = pre_pad_ui + cfg.pre_ui + cfg.post_ui + 80
    if n_time < min_ui_total * m_sps:
        raise ValueError(
            f"df={df:.3e} Hz es demasiado grueso ({n_time // m_sps} UI < {min_ui_total} UI requeridos)."
        )

    # Banda espectral efectiva: TX gaussiano + RX Butterworth caen < 1e-12 por encima de 260 GHz
    if cfg.t_r_s > 0.0 and cfg.usar_butterworth:
        n_spec = min(n_fft_half, int(round(260.0e9 / df)) + 1)
    else:
        n_spec = n_fft_half
    f_spec = np.arange(n_spec, dtype=float) * df

    h_chan = _extrapolar_sdd21(f, s21, f_spec, df)

    # Espectro analítico exacto del pulso discreto de 1 UI en [pre_pad : pre_pad + m_sps]
    pre_pad = pre_pad_ui * m_sps
    w_dt = 2.0 * np.pi * f_spec * dt
    p_rect = np.empty(n_spec, dtype=complex)
    p_rect[0] = float(m_sps)
    nz = f_spec > 0.0
    p_rect[nz] = (
        np.exp(-1j * pre_pad * w_dt[nz])
        * (1.0 - np.exp(-1j * m_sps * w_dt[nz]))
        / (1.0 - np.exp(-1j * w_dt[nz]))
    )

    # Filtro TX gaussiano (ec. 93A-46) y filtro RX Butterworth de 4.º orden (ec. 93A-20)
    if cfg.t_r_s > 0.0:
        h_t = np.exp(-((np.pi * f_spec * cfg.t_r_s / 1.6832) ** 2))
    else:
        h_t = np.ones_like(f_spec)

    if cfg.usar_butterworth:
        s_rel = 1j * f_spec / (cfg.f_r_rel * cfg.fb_hz)
        h_r = 1.0 / (s_rel**4 + 2.613126 * s_rel**3 + 3.414214 * s_rel**2 + 2.613126 * s_rel + 1.0)
    else:
        h_r = np.ones_like(f_spec, dtype=complex)

    spec_base = h_chan * p_rect * h_t * h_r * cfg.a_v

    # Construcción vectorizada de la rejilla CTLE
    if cfg.usar_ctle:
        g_dc_list = cfg.g_dc_db_vals
        g_hp_list = cfg.g_dc_hp_db_vals
    else:
        g_dc_list = (0.0,)
        g_hp_list = (0.0,)

    ctle_pairs = [(g_dc, g_hp) for g_dc in g_dc_list for g_hp in g_hp_list]
    n_ctle = len(ctle_pairs)

    s_f = 1j * f_spec
    if cfg.usar_ctle:
        ctle_denom = (1.0 + s_f / cfg.f_p1_hz) * (1.0 + s_f / cfg.f_p2_hz)
        hp_denom = 1.0 + s_f / cfg.f_hp_pz_hz
        g_arr = 10.0 ** (np.array([p[0] for p in ctle_pairs])[:, None] / 20.0)
        gh_arr = 10.0 ** (np.array([p[1] for p in ctle_pairs])[:, None] / 20.0)
        h_ctf_all = (
            ((g_arr + s_f[None, :] / cfg.f_z_hz) / ctle_denom[None, :])
            * ((gh_arr + s_f[None, :] / cfg.f_hp_pz_hz) / hp_denom[None, :])
        )
    else:
        h_ctf_all = np.ones((1, n_spec), dtype=complex)

    df_ghz = df / 1e9
    # Ec. 93A-35
    sigma_n_all = np.sqrt(
        cfg.eta_0 * np.sum(np.abs(h_r[None, 1:] * h_ctf_all[:, 1:]) ** 2, axis=1) * df_ghz
    )

    # IFFT única en lote (cero padding implícito con n=n_time cuando n_spec < n_fft_half)
    sbr_ctle_all = np.fft.irfft(h_ctf_all * spec_base[None, :], n=n_time, axis=1)

    # Matriz TX FFE, forma cuadrática (N_ffe, 25) y desplazamientos [-3, -2, -1, 0, +1] UI
    mat_ffe = _construir_matriz_txffe(cfg)
    n_ffe = mat_ffe.shape[0]
    mat_quad = (mat_ffe[:, :, None] * mat_ffe[:, None, :]).reshape(n_ffe, 25)
    tap_lags = np.array([-3 * m_sps, -2 * m_sps, -1 * m_sps, 0, m_sps], dtype=int)

    sigma_x = float(np.sqrt((cfg.levels**2 - 1) / (3.0 * (cfg.levels - 1) ** 2)))
    n_dfe = len(cfg.b_max) if cfg.usar_dfe else 0
    bmax_arr = np.asarray(cfg.b_max, dtype=float)
    bmin_arr = np.asarray(cfg.b_min, dtype=float)
    max_dfe1 = float(bmax_arr[0]) if n_dfe > 0 else 0.0

    # Offsets de muestras alrededor del cursor
    idx_cursor_col = cfg.pre_ui
    pre_off = np.arange(-cfg.pre_ui, 0, dtype=int) * m_sps
    far_off = np.arange(1 + n_dfe, cfg.post_ui + 1, dtype=int) * m_sps
    tail_off = np.concatenate([pre_off, far_off])
    cur_dfe_off = np.arange(0, 1 + n_dfe, dtype=int) * m_sps
    all_ui_off = np.arange(-cfg.pre_ui, cfg.post_ui + 1, dtype=int) * m_sps

    snr_tx_factor = (cfg.levels - 1) / cfg.r_lm * (10.0 ** (-cfg.snr_tx_db / 20.0))
    sigma_j_scale = float(np.hypot(cfg.a_dd_ui, cfg.sigma_rj_ui)) * sigma_x
    mm_k = np.arange(0, 2 * m_sps + 1, dtype=int)

    best_fom = -np.inf
    best_meta: tuple | None = None

    for ic in range(n_ctle):
        s_ctle = sbr_ctle_all[ic]
        sigma_n = float(sigma_n_all[ic])

        lim_pico = n_time - (cfg.post_ui + 12) * m_sps
        init_max = int(np.argmax(s_ctle[:lim_pico]))

        ws = max((cfg.pre_ui + 5) * m_sps, init_max - 7 * m_sps)
        we = min(lim_pico, init_max + 9 * m_sps)
        wl = we - ws
        if wl <= 7 * m_sps:
            continue

        grid_win = np.arange(ws, we, dtype=int)
        s_win_shifted = np.vstack([s_ctle[grid_win - lag] for lag in tap_lags])
        sbr_win = mat_ffe @ s_win_shifted  # (N_ffe, wl)

        ss = 3 * m_sps
        se = wl - 3 * m_sps - 1
        peak_local = ss + np.argmax(sbr_win[:, ss:se], axis=1)
        max_vals = sbr_win[np.arange(n_ffe), peak_local]

        # Último cruce ascendente de 0.01 * max_val en [c_min .. c_max]
        c_min = max(m_sps, int(peak_local.min()) - 4 * m_sps)
        c_max = int(peak_local.max())
        s_band = sbr_win[:, c_min : c_max + 1]
        above = s_band >= (0.01 * max_vals)[:, None]
        cols_band = np.arange(c_min, c_max)[None, :]
        min_col_band = np.maximum(m_sps, peak_local - 4 * m_sps)[:, None]
        cand = (~above[:, :-1]) & above[:, 1:] & (cols_band < peak_local[:, None]) & (cols_band >= min_col_band)
        has_zx = np.any(cand, axis=1)
        if not np.any(has_zx):
            continue

        rows_v = np.flatnonzero(has_zx)
        zxi_local = (c_max - 1) - np.argmax(cand[rows_v, ::-1], axis=1)
        zxi_global = ws + zxi_local

        # Deduplicación de zxi_global para evaluar criterio MM / Mod-MM en BLAS por bloque
        uz, iz = np.unique(zxi_global, return_inverse=True)
        mm_u = uz[:, None] + mm_k[None, :]  # (Kz, 2*M+1)
        v_cur = s_ctle[mm_u[:, None, :] - tap_lags[None, :, None]]
        v_post = s_ctle[mm_u[:, None, :] + m_sps - tap_lags[None, :, None]]
        v_pre = None if cfg.cdr == "Mod-MM" else s_ctle[mm_u[:, None, :] - m_sps - tap_lags[None, :, None]]

        wf = mat_ffe[rows_v]
        mm_metric = np.empty((len(rows_v), 2 * m_sps + 1), dtype=float)
        for k in range(len(uz)):
            mk = iz == k
            w_k = wf[mk]
            s_cur_k = w_k @ v_cur[k]
            s_post_k = w_k @ v_post[k]
            if cfg.cdr == "Mod-MM":
                mm_metric[mk] = np.abs(s_post_k - max_dfe1 * s_cur_k)
            else:
                s_pre_k = w_k @ v_pre[k]
                mm_metric[mk] = np.abs(s_pre_k - np.maximum(s_post_k - max_dfe1 * s_cur_k, 0.0))

        mm_off = np.argmin(mm_metric, axis=1)
        cursor_global = zxi_global + mm_off

        # Deduplicación de cursores y evaluación mediante matrices de Gram (5 x 5)
        uc, inv = np.unique(cursor_global, return_inverse=True)
        v_tail = s_ctle[uc[:, None, None] + tail_off[None, None, :] - tap_lags[None, :, None]]
        g_tail = np.einsum("kfi,kgi->kfg", v_tail, v_tail).reshape(len(uc), 25)
        v_j = 0.5 * m_sps * (
            s_ctle[uc[:, None, None] + all_ui_off[None, None, :] + 1 - tap_lags[None, :, None]]
            - s_ctle[uc[:, None, None] + all_ui_off[None, None, :] - 1 - tap_lags[None, :, None]]
        )
        g_j = np.einsum("kfi,kgi->kfg", v_j, v_j).reshape(len(uc), 25)
        v_cd = s_ctle[uc[:, None, None] + cur_dfe_off[None, None, :] - tap_lags[None, :, None]]

        mq = mat_quad[rows_v]
        cd = np.empty((len(rows_v), 1 + n_dfe), dtype=float)
        tail_sq = np.empty(len(rows_v), dtype=float)
        hj_sq = np.empty(len(rows_v), dtype=float)
        for k in range(len(uc)):
            mk = inv == k
            cd[mk] = wf[mk] @ v_cd[k]
            tail_sq[mk] = mq[mk] @ g_tail[k]
            hj_sq[mk] = mq[mk] @ g_j[k]
        tail_sq = np.maximum(tail_sq, 0.0)
        hj_sq = np.maximum(hj_sq, 0.0)

        cursor_val = cd[:, 0]
        valid_cur = cursor_val > 1e-6
        if not np.any(valid_cur):
            continue

        a_s_vec = cfg.r_lm * cursor_val / (cfg.levels - 1)
        if n_dfe > 0:
            dfe_cursors = cd[:, 1:]
            actual_dfe = np.clip(
                dfe_cursors,
                cursor_val[:, None] * bmin_arr[None, :],
                cursor_val[:, None] * bmax_arr[None, :],
            )
            ed_sq = np.sum((dfe_cursors - actual_dfe) ** 2, axis=1)
        else:
            ed_sq = 0.0

        sigma_isi_vec = sigma_x * np.sqrt(tail_sq + ed_sq)
        sigma_j_vec = sigma_j_scale * np.sqrt(hj_sq)
        sigma_tx_vec = snr_tx_factor * a_s_vec
        total_noise_vec = np.maximum(
            np.sqrt(sigma_isi_vec**2 + sigma_j_vec**2 + sigma_n**2 + sigma_tx_vec**2),
            1e-18,
        )
        fom_vec = 20.0 * np.log10(np.maximum(a_s_vec, 1e-18) / total_noise_vec)
        fom_vec[~valid_cur] = -np.inf

        local_best_idx = int(np.argmax(fom_vec))
        local_best_fom = float(fom_vec[local_best_idx])
        if local_best_fom > best_fom:
            best_fom = local_best_fom
            best_meta = (
                ic,
                int(rows_v[local_best_idx]),
                int(cursor_global[local_best_idx]),
                float(sigma_isi_vec[local_best_idx]),
                float(sigma_j_vec[local_best_idx]),
                sigma_n,
                float(sigma_tx_vec[local_best_idx]),
            )

    if best_meta is None:
        raise RuntimeError("No se encontró una configuración válida de cursor para evaluar EH PAM-4.")

    (
        ic_best,
        fi_best,
        cursor_best,
        sigma_isi_best,
        sigma_j_best,
        sigma_n_best,
        sigma_tx_best,
    ) = best_meta

    sc_best = sbr_ctle_all[ic_best]
    w_best = mat_ffe[fi_best]
    s_ui_best = sum(w_best[t] * sc_best[cursor_best + all_ui_off - tap_lags[t]] for t in range(5))
    h_j_best = 0.5 * m_sps * sum(
        w_best[t] * (sc_best[cursor_best + all_ui_off + 1 - tap_lags[t]] - sc_best[cursor_best + all_ui_off - 1 - tap_lags[t]])
        for t in range(5)
    )
    cursor_val_best = float(s_ui_best[idx_cursor_col])
    a_s_best = float(cfg.r_lm * cursor_val_best / (cfg.levels - 1))
    pre_best = s_ui_best[:idx_cursor_col]
    far_best = s_ui_best[idx_cursor_col + 1 + n_dfe :]
    if n_dfe > 0:
        dfe_cur_best = s_ui_best[idx_cursor_col + 1 : idx_cursor_col + 1 + n_dfe]
        actual_dfe_best = np.clip(dfe_cur_best, cursor_val_best * bmin_arr, cursor_val_best * bmax_arr)
        excess_dfe_best = dfe_cur_best - actual_dfe_best
        dfe_taps_best = tuple(float(x) for x in (actual_dfe_best / cursor_val_best))
    else:
        excess_dfe_best = np.array([], dtype=float)
        dfe_taps_best = ()

    residual_best = np.concatenate([pre_best, excess_dfe_best, far_best])
    g_dc_best, g_hp_best = ctle_pairs[ic_best]
    tx_ffe_best = tuple(float(x) for x in w_best)

    # Ec. 93A-41 y 93A-45 en el punto óptimo de FOM
    sigma_rjit = cfg.sigma_rj_ui * sigma_x * float(np.linalg.norm(h_j_best))
    sigma_g = float(np.sqrt(sigma_rjit**2 + sigma_n_best**2 + sigma_tx_best**2))
    a_dd_hj = cfg.a_dd_ui * h_j_best

    a_ni_best = _a_ni_desde_pdf(
        residual_isi_v=residual_best,
        a_dd_hj_v=a_dd_hj,
        sigma_g_v=sigma_g,
        levels=cfg.levels,
        der0=cfg.der0,
        a_s_v=a_s_best,
    )

    # Línea 521 de COM 3.70: VEO_mV con signo (sin recortar a cero)
    eh_mv = 2000.0 * (a_s_best - a_ni_best)
    com_canal_db = float(20.0 * np.log10(max(a_s_best, 1e-18) / max(a_ni_best, 1e-18)))

    return ResultadoReceptorPAM4(
        eh_mv=float(eh_mv),
        a_s_mv=float(a_s_best * 1000.0),
        a_ni_mv=float(a_ni_best * 1000.0),
        com_canal_db=com_canal_db,
        fom_db=float(best_fom),
        cursor_idx=cursor_best,
        g_dc_db=g_dc_best,
        g_dc_hp_db=g_hp_best,
        tx_ffe=tx_ffe_best,
        dfe_taps=dfe_taps_best,
        sigma_isi_mv=float(sigma_isi_best * 1000.0),
        sigma_j_mv=float(sigma_j_best * 1000.0),
        sigma_n_mv=float(sigma_n_best * 1000.0),
        sigma_tx_mv=float(sigma_tx_best * 1000.0),
    )
