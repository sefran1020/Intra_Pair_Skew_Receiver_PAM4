"""Utilidades de bitácora y registro de corridas."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

RAIZ_PROY = Path(__file__).resolve().parents[2]
REGISTRO_CSV = RAIZ_PROY / "datos" / "registro_de_corridas.csv"
BITACORA_MD = RAIZ_PROY / "datos" / "bitacora_ejecucion.md"
DESVIOS_MD = RAIZ_PROY / "datos" / "registro_desvios.md"

COLUMNAS_REGISTRO = [
    "id_corrida",
    "fecha",
    "objetivo",
    "laminado",
    "dimension",
    "eleccion_evaluada",
    "malla_nivel",
    "fmax_GHz",
    "paso_MHz",
    "correccion_causal_pasiva",
    "version_CST",
    "version_codigo",
    "sha256_touchstone",
    "causalidad_ok",
    "pasividad_ok",
    "EH_mV",
    "COM_dB",
    "delta_EH_mV",
    "delta_COM_dB",
    "falla_y_causa",
    "observaciones",
]


def inicializar_registros() -> None:
    """Crea bitácora y registro de desvíos si no existen."""
    if not BITACORA_MD.exists():
        BITACORA_MD.write_text(
            "# Bitácora de ejecución experimental\n\n"
            "Entradas fechadas indexadas por objetivo secundario (`OE1`–`OE4`).\n\n",
            encoding="utf-8",
        )
    if not DESVIOS_MD.exists():
        DESVIOS_MD.write_text(
            "# Registro de desvíos respecto del plan\n\n"
            "| Fecha | Qué se planificó | Qué se ejecutó | Por qué cambió | Qué arrastra |\n"
            "| --- | --- | --- | --- | --- |\n",
            encoding="utf-8",
        )


def registrar_corridas(filas: list[dict[str, object]], reemplazar_objetivo: str | None = None) -> None:
    """Escribe/anexa filas en datos/registro_de_corridas.csv sin duplicar id_corrida."""
    REGISTRO_CSV.parent.mkdir(parents=True, exist_ok=True)
    existentes: list[dict[str, str]] = []
    if REGISTRO_CSV.exists():
        with REGISTRO_CSV.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if reemplazar_objetivo and row.get("objetivo") == reemplazar_objetivo:
                    continue
                existentes.append(row)

    por_id = {row["id_corrida"]: row for row in existentes}
    for row in filas:
        norm = {col: str(row.get(col, "")) for col in COLUMNAS_REGISTRO}
        por_id[norm["id_corrida"]] = norm

    with REGISTRO_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNAS_REGISTRO)
        writer.writeheader()
        for row in por_id.values():
            writer.writerow(row)


def agregar_bitacora(objetivo: str, titulo: str, cuerpo_md: str) -> None:
    """Añade una entrada fechada a bitacora_ejecucion.md."""
    inicializar_registros()
    fecha = datetime.now().strftime("%Y-%m-%d %H:%M")
    bloque = f"## [{fecha}] {objetivo} — {titulo}\n\n{cuerpo_md.strip()}\n\n"
    BITACORA_MD.write_text(BITACORA_MD.read_text(encoding="utf-8") + bloque, encoding="utf-8")


def agregar_desvio(declarado: str, ejecutado: str, motivo: str, arrastre: str) -> None:
    """Añade una fila a registro_desvios.md si no está repetida."""
    inicializar_registros()
    fecha = datetime.now().strftime("%Y-%m-%d")
    fila = f"| {fecha} | {declarado} | {ejecutado} | {motivo} | {arrastre} |\n"
    txt = DESVIOS_MD.read_text(encoding="utf-8")
    if ejecutado not in txt:
        DESVIOS_MD.write_text(txt + fila, encoding="utf-8")
