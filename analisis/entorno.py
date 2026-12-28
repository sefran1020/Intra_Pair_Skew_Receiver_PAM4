"""Localiza las herramientas externas sin rutas fijas.

Cada herramienta se busca en este orden: variable de entorno y luego PATH.
    OCTAVE_CLI    ejecutable de GNU Octave
    LTSPICE_EXE   ejecutable de LTspice
    CST_WORK_DIR  carpeta de trabajo de CST (ruta corta; por omisión, la temporal del sistema)
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile


def _buscar(variable: str, *nombres: str) -> Path:
    valor = os.environ.get(variable)
    if valor:
        return Path(valor).expanduser()
    for nombre in nombres:
        ruta = shutil.which(nombre)
        if ruta:
            return Path(ruta)
    return Path(nombres[0])  # no existe: quien la usa informa el error


OCTAVE_CLI = _buscar("OCTAVE_CLI", "octave-cli", "octave")
LTSPICE_EXE = _buscar("LTSPICE_EXE", "LTspice", "XVIIx64")
CST_WORK_DIR = Path(os.environ.get("CST_WORK_DIR") or Path(tempfile.gettempdir()) / "cst_work")


def abrir_cst():
    """Abre CST Studio Suite por COM. Solo funciona en Windows con pywin32 y CST instalados."""
    try:
        import win32com.client
    except ImportError as exc:
        raise RuntimeError("CST requiere Windows, pywin32 y CST Studio Suite") from exc
    return win32com.client.DispatchEx("CSTStudio.Application")
