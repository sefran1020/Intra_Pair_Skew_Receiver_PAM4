"""Checks that need no external simulator: file integrity, reported values and 2-D solver."""

import csv
import hashlib
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_checksums():
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name


def test_reproduce(tmp_path):
    done = subprocess.run([sys.executable, str(ROOT / "reproduce.py"), str(tmp_path)],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True,
                          encoding="utf-8")
    assert done.returncode == 0, done.stderr
    assert "estimate 16.5877 ps" in done.stdout
    assert {p.name for p in tmp_path.iterdir()} == {"sensitivity.pdf", "threshold.pdf"}


def _cases():
    base = ROOT / "datos" / "campana"
    picked = []
    for name, wanted in [("oe4/muestras_oe4.csv", {("megtron6", "0"), ("fr4", "0")}),
                         ("oe4/barrido_umbral_oe4.csv", {("megtron6", "9")})]:
        with (base / name).open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if (row["laminado"], row["idx"]) in wanted and row["conjunto"] != "val":
                    picked.append(row)
    return picked


@pytest.mark.parametrize("row", _cases(), ids=lambda r: r["id_corrida"])
def test_eye_height_recomputed(row, tmp_path):
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from campana.correr_oe4_regimen_mitigado import _evaluar_muestra_oe4_2d

    numbers = [float(row[k]) for k in ("w_um", "delta_dk", "rel_df", "rz_um", "skew_ps")]
    task = (row["id_corrida"], row["laminado"], row["conjunto"], int(row["idx"]), *numbers,
            row["modelo_dielectrico"], row["modelo_rugosidad"], 5, 70, 20, str(tmp_path / "case.s4p"))
    result = _evaluar_muestra_oe4_2d(task)
    assert abs(result["EH_mV"] - float(row["EH_mV"])) < 1e-3
    assert abs(result["il_nyq_db"] - float(row["il_nyq_db"])) < 1e-4
