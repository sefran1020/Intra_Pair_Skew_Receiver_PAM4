"""Verificación cruzada de respuesta al pulso en LTspice 26.0 vs Python."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import numpy as np

from entorno import LTSPICE_EXE
from solver2d import GeometriaStripline, PERFILES_LAMINADO, resolver_seccion_2d, simular_linea_250mm
from solver2d.receptor_pam4 import _extrapolar_sdd21

W0_FIT = 2.0 * np.pi * 20.0e9


def _particionar_polos(polos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Separa polos reales y polos complejos con parte imaginaria positiva."""
    reales = polos[np.abs(polos.imag) < 1e-10].real
    cplx = polos[polos.imag >= 1e-10]
    return reales, cplx


def _matriz_base_real(sn: np.ndarray, reales: np.ndarray, cplx: np.ndarray) -> np.ndarray:
    """Construye base real [1/(s-p_r), phi1_k, phi2_k] garantizando residuos conjugados."""
    cols = []
    for p in reales:
        cols.append(1.0 / (sn - p))
    for p in cplx:
        t1 = 1.0 / (sn - p)
        t2 = 1.0 / (sn - np.conj(p))
        cols.append(t1 + t2)
        cols.append(1j * (t1 - t2))
    return np.column_stack(cols)


def _vector_fitting(
    f_hz: np.ndarray,
    h_resp: np.ndarray,
    n_pares: int = 7,
    iters: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ajuste racional estable por Vector Fitting (Gustavsen & Semlyen, 1999)."""
    sn = 1j * 2.0 * np.pi * f_hz / W0_FIT
    betas = np.geomspace(0.03, 3.3, n_pares)
    polos = np.concatenate([-0.04 * betas + 1j * betas, -0.04 * betas - 1j * betas])

    pesos = np.where(f_hz <= 40.0e9, 1.0, 0.45)
    pesos[0] = 6.0

    for _ in range(iters):
        reales, cplx = _particionar_polos(polos)
        phi = _matriz_base_real(sn, reales, cplx)
        n_pol = phi.shape[1]

        # [Phi(s), 1, -h(s)*Phi(s)] * [c; d; c_tilde] = h(s)
        a_cplx = np.hstack([phi, np.ones((len(sn), 1), dtype=complex), -h_resp[:, None] * phi])
        a_w = a_cplx * pesos[:, None]
        b_w = h_resp * pesos
        mr = np.vstack([a_w.real, a_w.imag])
        br = np.concatenate([b_w.real, b_w.imag])
        sol, *_ = np.linalg.lstsq(mr, br, rcond=None)
        c_tilde = sol[n_pol + 1 :]

        # Ceros de sigma(s) = eig(A - b * c_tilde^T) en realización real de bloques 1x1 y 2x2
        n_st = len(reales) + 2 * len(cplx)
        amat = np.zeros((n_st, n_st), dtype=float)
        bvec = np.zeros(n_st, dtype=float)
        idx = 0
        for p in reales:
            amat[idx, idx] = float(p)
            bvec[idx] = 1.0
            idx += 1
        for p in cplx:
            amat[idx, idx] = float(p.real)
            amat[idx, idx + 1] = float(p.imag)
            amat[idx + 1, idx] = -float(p.imag)
            amat[idx + 1, idx + 1] = float(p.real)
            bvec[idx] = 2.0
            idx += 2

        hmat = amat - np.outer(bvec, c_tilde)
        polos_nuevos = np.linalg.eigvals(hmat)
        # Estabilizar polos forzando Re(p) <= -1e-4
        polos = np.where(polos_nuevos.real > -1e-4, -np.abs(polos_nuevos.real) - 1e-4 + 1j * polos_nuevos.imag, polos_nuevos)

    # Ajuste lineal final estrictamente propio con polos estables fijos
    reales, cplx = _particionar_polos(polos)
    phi = _matriz_base_real(sn, reales, cplx)
    mr = np.vstack([(phi * pesos[:, None]).real, (phi * pesos[:, None]).imag])
    br = np.concatenate([(h_resp * pesos).real, (h_resp * pesos).imag])
    coef, *_ = np.linalg.lstsq(mr, br, rcond=None)

    n_re = len(reales)
    c_re = coef[:n_re]
    c_cp = coef[n_re:].reshape(-1, 2)
    return reales, c_re, cplx, c_cp


def _evaluar_racional(sn: np.ndarray, reales: np.ndarray, c_re: np.ndarray, cplx: np.ndarray, c_cp: np.ndarray) -> np.ndarray:
    """Evalúa R(s_n) en fracciones parciales reales."""
    y = np.zeros_like(sn, dtype=complex)
    for p, c in zip(reales, c_re):
        y += c / (sn - p)
    for p, (c1, c2) in zip(cplx, c_cp):
        y += c1 * (1.0 / (sn - p) + 1.0 / (sn - np.conj(p))) + c2 * 1j * (1.0 / (sn - p) - 1.0 / (sn - np.conj(p)))
    return y


def _expresion_laplace_fracciones(reales: np.ndarray, c_re: np.ndarray, cplx: np.ndarray, c_cp: np.ndarray) -> str:
    """Genera suma de términos de 1.er y 2.º orden en (s/W0) para LTspice Laplace=."""
    terminos: list[str] = []
    for p, c in zip(reales, c_re):
        a = -float(p)
        terminos.append(f"(({c:.10e})/((s/W0)+({a:.10e})))")
    for p, (c1, c2) in zip(cplx, c_cp):
        al = float(p.real)
        be = float(p.imag)
        b1 = 2.0 * float(c1)
        b0 = -2.0 * (float(c1) * al + float(c2) * be)
        a1 = -2.0 * al
        a0 = al * al + be * be
        terminos.append(f"((({b1:.10e})*(s/W0)+({b0:.10e}))/((s/W0)*(s/W0)+({a1:.10e})*(s/W0)+({a0:.10e})))")
    return "(" + "+".join(terminos) + ")"


def leer_raw_tran(ruta: Path) -> tuple[np.ndarray, np.ndarray]:
    """Lee un .raw binario (.tran) generado por LTspice y devuelve (t, V(out))."""
    rb = ruta.read_bytes()
    es_utf16 = len(rb) > 1 and rb[1] == 0
    marca = "Binary:\n".encode("utf-16-le") if es_utf16 else b"Binary:\n"
    idx = rb.find(marca)
    if idx == -1:
        raise RuntimeError(f"Formato .raw inesperado en {ruta}")
    off = idx + len(marca)
    cab = rb[:idx].decode("utf-16-le" if es_utf16 else "latin-1", errors="ignore")
    nvars = int(re.search(r"No\. Variables:\s*(\d+)", cab).group(1))
    npts = int(re.search(r"No\. Points:\s*(\d+)", cab).group(1))
    nombres: list[str] = []
    cap = False
    for lin in cab.splitlines():
        if lin.strip().startswith("Variables:"):
            cap = True
            continue
        if cap:
            toks = lin.split()
            if len(toks) >= 2 and toks[0].isdigit():
                nombres.append(toks[1])
            if len(nombres) == nvars:
                break
    buf = rb[off:]
    bloque_mixto = 8 + 4 * (nvars - 1)
    bloque_double = 8 * nvars
    if len(buf) >= npts * bloque_double and abs(len(buf) - npts * bloque_double) < abs(len(buf) - npts * bloque_mixto):
        arr = np.frombuffer(buf[: npts * bloque_double], dtype="<f8").reshape(npts, nvars)
        t = arr[:, 0].copy()
        idx_out = next(i for i, n in enumerate(nombres) if n.lower() == "v(out)")
        v_out = arr[:, idx_out].copy()
    else:
        dt_rec = np.dtype([("t", "<f8")] + [(f"v{i}", "<f4") for i in range(nvars - 1)])
        rec = np.frombuffer(buf[: npts * bloque_mixto], dtype=dt_rec)
        t = np.abs(rec["t"].astype(float))
        idx_out = next(i for i, n in enumerate(nombres) if n.lower() == "v(out)")
        v_out = rec[f"v{idx_out - 1}"].astype(float)
    return t, v_out


def ejecutar_verificacion_ltspice(out_dir: Path) -> dict[str, float]:
    """Ejecuta LTspice 26.0 sobre el canal Megtron 6 de 250 mm y compara con Python."""
    if not LTSPICE_EXE.exists():
        raise FileNotFoundError(f"No se encontró LTspice en {LTSPICE_EXE}; defina LTSPICE_EXE")

    out_dir.mkdir(parents=True, exist_ok=True)
    f_hz = np.arange(0.0, 70.0e9 + 1e6, 20.0e6)
    geom = GeometriaStripline(w=83.87658e-6, s=150.0e-6, t=18.0e-6, h1=100.0e-6, h2=100.0e-6)
    fem = resolver_seccion_2d(geom, eps_r=3.34, nivel_malla=4)
    m6 = PERFILES_LAMINADO["megtron6"]
    lin = simular_linea_250mm(fem, f_hz, laminado="megtron6", rq_um=m6.rq_nom_um)

    # Extraer retardo causal estricto por debajo de tau_hf para garantizar residuo causal
    tau_hf = float(-np.unwrap(np.angle(lin.sdd21))[-1] / (2.0 * np.pi * f_hz[-1]))
    td = 0.985 * tau_hf

    mask = f_hz <= 60.0e9
    f_b = f_hz[mask]
    residuo = lin.sdd21[mask] * np.exp(1j * 2.0 * np.pi * f_b * td)

    mejor = None
    for n_pares in (6, 7, 8):
        reales, c_re, cplx, c_cp = _vector_fitting(f_b, residuo, n_pares=n_pares, iters=10)
        sn_b = 1j * 2.0 * np.pi * f_b / W0_FIT
        hf = _evaluar_racional(sn_b, reales, c_re, cplx, c_cp)
        err_rms = float(np.linalg.norm(hf - residuo) / np.linalg.norm(residuo))
        if mejor is None or err_rms < mejor[0]:
            mejor = (err_rms, n_pares, reales, c_re, cplx, c_cp)
    err_fit_rel, n_pares_opt, reales, c_re, cplx, c_cp = mejor

    fb = 53.125e9
    t_ui = 1.0 / fb
    w_rx = 2.0 * np.pi * 0.75 * fb
    t_ramp = 7.5e-12 / 0.6
    t_start = 50.0e-12
    t_end_sim = td + t_start + 1.2e-9

    expr_rs = _expresion_laplace_fracciones(reales, c_re, cplx, c_cp)
    # Filtro Butterworth 4.o orden en multiplicación explícita sin ^ ni **
    expr_rx = (
        "1/(1+(s/WR)*(2.61312593+(s/WR)*(3.41421356+(s/WR)*(2.61312593+(s/WR)))))"
    )

    cir_path = out_dir / "pulso_m6_verificacion.cir"
    raw_path = out_dir / "pulso_m6_verificacion.raw"
    for p in (raw_path, out_dir / "pulso_m6_verificacion.log"):
        if p.exists():
            p.unlink()

    cir_txt = "\n".join([
        "* Verificacion cruzada canal dispersivo Megtron 6 250 mm",
        f".param Td={td:.8e} W0={W0_FIT:.8e} WR={w_rx:.8e}",
        (
            f"V1 in 0 PWL(0 0 {t_start:.6e} 0 {t_start + t_ramp:.6e} 1 "
            f"{t_start + t_ui:.6e} 1 {t_start + t_ui + t_ramp:.6e} 0 {t_end_sim:.6e} 0)"
        ),
        f"B1 nr 0 V=V(in) Laplace={expr_rs} nfft=65536 window=2.5n mtol=0.1",
        f"B2 nrx 0 V=V(nr) Laplace={expr_rx} nfft=65536 window=1.5n",
        "B3 out 0 V=delay(V(nrx), {Td}, {2*Td})",
        "R1 out 0 1G",
        f".tran 0 {t_end_sim:.6e} 0 0.2p",
        ".options plotwinsize=0",
        ".end",
        "",
    ])
    cir_path.write_text(cir_txt, encoding="ascii")

    subprocess.run([str(LTSPICE_EXE), "-b", str(cir_path)], cwd=str(out_dir), check=True)
    if not raw_path.exists():
        raise RuntimeError(f"LTspice no generó {raw_path}")
    t_lt, v_lt = leer_raw_tran(raw_path)

    # Referencia Python sobre idéntico estímulo PWL
    df = 20.0e6
    n_fft_half = int(round(250.0e9 / df)) + 1
    f_grid = np.arange(n_fft_half, dtype=float) * df
    n_time = 2 * (n_fft_half - 1)
    dt = 1.0 / (n_time * df)
    t_py = np.arange(n_time, dtype=float) * dt

    v_in = np.interp(
        t_py,
        [0.0, t_start, t_start + t_ramp, t_start + t_ui, t_start + t_ui + t_ramp, t_py[-1]],
        [0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
    )
    spec_in = np.fft.rfft(v_in)

    s_rel_g = 1j * f_grid / (0.75 * fb)
    h_rx_g = 1.0 / (s_rel_g**4 + 2.61312593 * s_rel_g**3 + 3.41421356 * s_rel_g**2 + 2.61312593 * s_rel_g + 1.0)

    sn_full = 1j * 2.0 * np.pi * f_grid / W0_FIT
    h_fit_grid = _evaluar_racional(sn_full, reales, c_re, cplx, c_cp) * np.exp(-1j * 2.0 * np.pi * f_grid * td)
    v_py_fit = np.fft.irfft(spec_in * h_fit_grid * h_rx_g, n=n_time)

    h_sdd_g = _extrapolar_sdd21(f_hz, lin.sdd21, f_grid, df)
    v_py_direct = np.fft.irfft(spec_in * h_sdd_g * h_rx_g, n=n_time)

    w_cmp = (t_py >= td - 50e-12) & (t_py <= td + 500e-12)
    v_lt_i = np.interp(t_py[w_cmp], t_lt, v_lt)
    span_v = float(np.max(v_py_direct[w_cmp]) - np.min(v_py_direct[w_cmp]))
    nrmse_fit_pct = float(100.0 * np.sqrt(np.mean((v_lt_i - v_py_fit[w_cmp]) ** 2)) / max(span_v, 1e-12))
    nrmse_direct_pct = float(100.0 * np.sqrt(np.mean((v_lt_i - v_py_direct[w_cmp]) ** 2)) / max(span_v, 1e-12))
    diff_pico_mv = float(1000.0 * abs(np.max(v_lt_i) - np.max(v_py_direct[w_cmp])))

    resumen = {
        "td_ns": float(td * 1e9),
        "orden_racional_polos": int(len(reales) + 2 * len(cplx)),
        "error_ajuste_espectral_pct": float(100.0 * err_fit_rel),
        "nrmse_ltspice_vs_python_racional_pct": nrmse_fit_pct,
        "nrmse_ltspice_vs_python_directo_pct": nrmse_direct_pct,
        "pico_ltspice_v": float(np.max(v_lt_i)),
        "pico_python_directo_v": float(np.max(v_py_direct[w_cmp])),
        "diff_pico_mv": diff_pico_mv,
    }
    (out_dir / "resumen_ltspice.json").write_text(json.dumps(resumen, indent=2), encoding="utf-8")
    return resumen
