"""Verificacion independiente del lector Touchstone parcheado.

Lee el .s4p sin usar el codigo COM, calcula la perdida de insercion diferencial
|SDD21| en la frecuencia de Nyquist (26,5625 GHz) y la compara con el valor que
imprime el COM en Octave ("Insertion Loss at Nyquist").
Puertos del archivo: 1-2 y 3-4 son los dos tramos de la linea (S12 ~ 0,99 en DC),
asi que el par diferencial es entrada (1,3) y salida (2,4).
"""
import re
import sys
import numpy as np

archivo = sys.argv[1]
texto = open(archivo, encoding="latin-1").read()
texto = re.sub(r"![^\n]*", "", texto)
cabecera = re.search(r"#[^\n]*", texto).group(0).split()
cuerpo = texto[texto.index(cabecera[-1], texto.index("#")) + len(cabecera[-1]):]
num = np.array(cuerpo.split(), dtype=float)
num = num.reshape(-1, 33)
escala = {"HZ": 1, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}[cabecera[1].upper()]
f = num[:, 0] * escala
datos = num[:, 1:].reshape(-1, 4, 4, 2)
if cabecera[3].upper() != "RI":
    raise SystemExit("formato no RI: " + cabecera[3])
S = datos[..., 0] + 1j * datos[..., 1]          # S[k, fila, columna]
sdd21 = 0.5 * (S[:, 1, 0] - S[:, 1, 2] - S[:, 3, 0] + S[:, 3, 2])
fn = 53.125e9 / 2
il = -20 * np.log10(np.abs(np.interp(fn, f, sdd21.real) + 1j * np.interp(fn, f, sdd21.imag)))
print(f"puntos de frecuencia: {len(f)}; f max = {f[-1]/1e9:.2f} GHz; paso = {(f[1]-f[0])/1e6:.1f} MHz")
print(f"IL diferencial a {fn/1e9:.4f} GHz (independiente): {il:.4f} dB")
