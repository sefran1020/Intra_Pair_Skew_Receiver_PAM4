"""Evaluador en lote paralelo para COM 3.70 (IEEE 802.3ck KR d3.1) en GNU Octave."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from entorno import OCTAVE_CLI

RAIZ_CAMPANA = Path(__file__).resolve().parent
DIR_COM_PRUEBA = RAIZ_CAMPANA.parent / "com" / "prueba"
CONFIG_XLSX = DIR_COM_PRUEBA / "config_KR_d3p1.xlsx"
_PRIORIDAD_BAJA = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)


def _env_octave_monohilo() -> dict[str, str]:
    """Devuelve un entorno con BLAS/OpenMP restringidos a 1 hilo por worker."""
    env = os.environ.copy()
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[var] = "1"
    return env


def sha256_archivo(ruta: Path) -> str:
    """Calcula el digest SHA-256 hexadecimal de un archivo."""
    h = hashlib.sha256()
    with ruta.open("rb") as fh:
        for trozo in iter(lambda: fh.read(1 << 20), b""):
            h.update(trozo)
    return h.hexdigest()


def _asegurar_config_mat(work_dir: Path) -> Path:
    mat_path = work_dir / "config_KR_d3p1.mat"
    if mat_path.exists():
        return mat_path
    work_dir.mkdir(parents=True, exist_ok=True)
    xlsx_local = work_dir / "config_KR_d3p1.xlsx"
    if not xlsx_local.exists():
        shutil.copy2(CONFIG_XLSX, xlsx_local)
    script = work_dir / "prep_cfg.m"
    script.write_text(
        "\n".join([
            "pkg load io;",
            f"cd('{str(work_dir).replace(chr(92), '/')}');",
            "[~, ~, parameter] = xlsread('config_KR_d3p1.xlsx', 'COM_Settings');",
            "save('-v7', 'config_KR_d3p1.mat', 'parameter');",
        ]) + "\n",
        encoding="ascii",
    )
    subprocess.run(
        [str(OCTAVE_CLI), "--no-gui", "--quiet", str(script)],
        check=True,
        capture_output=True,
        text=True,
        env=_env_octave_monohilo(),
        creationflags=_PRIORIDAD_BAJA,
    )
    return mat_path


def _correr_chunk_octave(worker_id: int, items: list[tuple[str, Path]], config_mat: Path, base_tmp: Path) -> dict[str, dict[str, float]]:
    wdir = base_tmp / f"w_{worker_id}"
    wdir.mkdir(parents=True, exist_ok=True)
    cfg_worker = wdir / "config_KR_d3p1.mat"
    shutil.copy2(config_mat, cfg_worker)
    com_dir = str(DIR_COM_PRUEBA).replace("\\", "/")
    cfg_str = str(cfg_worker).replace("\\", "/")
    res_json = wdir / "resultados.txt"

    lineas = [
        "pkg load io;",
        f"addpath('{com_dir}');",
        "graphics_toolkit('gnuplot');",
        "set(0, 'defaultfigurevisible', 'off');",
        f"fid = fopen('{str(res_json).replace(chr(92), '/')}', 'w');",
    ]
    for sha, ruta_s4p in items:
        s4p_str = str(ruta_s4p.resolve()).replace("\\", "/")
        lineas.extend([
            f"r = com_ieee8023_93a_370('{cfg_str}', 0, 0, '{s4p_str}', "
            "'OP.DISPLAY_WINDOW', '0', 'OP.CSV_REPORT', '0', 'OP.SAVE_CONFIG2MAT', '0', "
            "'OP.pkg_len_select', '[2]', 'OP.ERL', '0', 'OP.TDR', '0');",
            f"fprintf(fid, '%s\\t%.12f\\t%.12f\\t%.12f\\t%.12f\\n', '{sha}', "
            "r.channel_operating_margin_dB, r.VEO_mV, r.FOM, r.available_signal_after_eq_mV);",
            "fflush(fid);",
        ])
    lineas.append("fclose(fid);")

    m_file = wdir / "run_chunk.m"
    m_file.write_text("\n".join(lineas) + "\n", encoding="ascii")
    proc = subprocess.run(
        [str(OCTAVE_CLI), "--no-gui", "--quiet", str(m_file)],
        cwd=str(wdir),
        capture_output=True,
        text=True,
        env=_env_octave_monohilo(),
        creationflags=_PRIORIDAD_BAJA,
        timeout=600,
    )
    if proc.returncode != 0 or not res_json.exists():
        # Reintentar leyendo campos mínimos si alguno de output_args cambiara
        raise RuntimeError(
            f"Octave worker {worker_id} falló (rc={proc.returncode}): {proc.stdout[-800:]}\n{proc.stderr[-800:]}"
        )

    salida: dict[str, dict[str, float]] = {}
    for ln in res_json.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        sha, com_s, veo_s, fom_s, as_s = ln.split("\t")
        salida[sha] = {
            "com_db": float(com_s),
            "veo_mv": float(veo_s),
            "fom_db": float(fom_s),
            "a_s_mv": float(as_s),
        }
    return salida


def evaluar_com_lote(
    rutas_s4p: list[Path],
    cache_path: Path,
    n_workers: int = 5,
) -> dict[str, dict[str, float]]:
    """Evalúa COM caso 2 (31/29 mm) para todos los .s4p dados, usando caché SHA-256."""
    if not OCTAVE_CLI.exists():
        raise FileNotFoundError(f"No se encontró octave-cli en {OCTAVE_CLI}; defina OCTAVE_CLI")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        cache: dict[str, dict[str, float]] = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        cache = {}

    mapa_sha: dict[str, Path] = {}
    pendientes: list[tuple[str, Path]] = []
    vistos: set[str] = set()
    for p in rutas_s4p:
        p_res = Path(p).resolve()
        sha = sha256_archivo(p_res)
        mapa_sha[str(p_res)] = sha
        if sha not in cache and sha not in vistos:
            vistos.add(sha)
            pendientes.append((sha, p_res))

    if pendientes:
        k_workers = max(1, min(int(n_workers), len(pendientes)))
        chunks: list[list[tuple[str, Path]]] = [[] for _ in range(k_workers)]
        for i, item in enumerate(pendientes):
            chunks[i % k_workers].append(item)

        with tempfile.TemporaryDirectory(prefix="com_batch_") as tmp_str:
            base_tmp = Path(tmp_str)
            cfg_mat = _asegurar_config_mat(base_tmp)
            with ThreadPoolExecutor(max_workers=k_workers) as pool:
                futs = [
                    pool.submit(_correr_chunk_octave, wid, chunk, cfg_mat, base_tmp)
                    for wid, chunk in enumerate(chunks)
                    if chunk
                ]
                for fut in futs:
                    cache.update(fut.result())

        tmp_cache = cache_path.with_suffix(".json.tmp")
        tmp_cache.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_cache, cache_path)

    return {str(Path(p).resolve()): cache[sha] for p, sha in ((Path(x), mapa_sha[str(Path(x).resolve())]) for x in rutas_s4p)}
