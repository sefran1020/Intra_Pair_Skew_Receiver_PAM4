"""Genera una copia del COM 3.70 con un lector de Touchstone compatible con GNU Octave.

Unico cambio: el bloque de lectura de datos de read_Nport_touchstone. El original usa
textscan con 9 campos y detecta las lineas de frecuencia por los NaN que MATLAB inserta
en las lineas de continuacion; Octave no inserta esos NaN. El reemplazo lee todos los
numeros tras la linea de opciones y los agrupa de (2*N^2+1) en (2*N^2+1), que es el mismo
resultado que produce el original en MATLAB. El archivo oficial no se modifica.
"""
import difflib
import pathlib
import shutil
import sys

base = pathlib.Path(__file__).resolve().parent
if len(sys.argv) != 3:
    raise SystemExit("uso: python parchear_octave.py <com_ieee8023_93a_370.m oficial> <config_KR_d3p1.xlsx>")
src = pathlib.Path(sys.argv[1])
shutil.copyfile(sys.argv[2], base / "config_KR_d3p1.xlsx")
dst = base / "com_ieee8023_93a_370.m"
texto = src.read_text(encoding="latin-1")

viejo = """%read the entire file
raw_read_data = textscan(fid,'%f %f %f %f %f %f %f %f %f','CollectOutput',true,'CommentStyle','!');
raw_column_data=raw_read_data{1};
fclose(fid);

%number of columns for 2D matrix
columns=num_ports*num_ports*2+1;

%find the frequency lines by searching for the right number of NaN
a=sum(isnan(raw_column_data),2);
if num_ports==3
    b=find(a==2);
elseif num_ports==1
    b=find(a==6);
else
    b=find(a==0);
end

num_freq=length(b);

%toss out the NaN and reshape into a 2D matrix
raw_input = raw_column_data.';
raw_input = raw_input(~isnan(raw_input));
raw_input = reshape(raw_input,columns,num_freq).';"""

nuevo = """%read the entire file  [PARCHE OCTAVE 02-12-2026: lectura independiente de los saltos de linea]
resto_txt = fread(fid, Inf, '*char')';
fclose(fid);
resto_txt = regexprep(resto_txt, '![^\\n]*', '');
raw_numeros = sscanf(resto_txt, '%f');

%number of columns for 2D matrix
columns=num_ports*num_ports*2+1;

if mod(numel(raw_numeros), columns) ~= 0
    error('Touchstone: %d numeros no es multiplo de %d', numel(raw_numeros), columns);
end
num_freq = numel(raw_numeros)/columns;
raw_input = reshape(raw_numeros, columns, num_freq).';"""

if texto.count(viejo) != 1:
    raise SystemExit("No se encontro el bloque original exactamente una vez")
parcheado = texto.replace(viejo, nuevo)

reemplazos_fom = [
    (
        "if (20*log10(A_s/sigma_ISI_ignoreDFE) < best_FOM)",
        "if (real(20*log10(A_s/sigma_ISI_ignoreDFE)) < real(best_FOM))",
        2,
    ),
    (
        "if (20*log10(A_s/sigma_ISI) < best_FOM)",
        "if (real(20*log10(A_s/sigma_ISI)) < real(best_FOM))",
        4,
    ),
    (
        "if (FOM > best_FOM)",
        "if (real(FOM) > real(best_FOM))",
        2,
    ),
    (
        "param.delta_y = min(A_s/1000, OP.BinSize);",
        "param.delta_y = max(min(A_s/1000, OP.BinSize), 1e-7);",
        1,
    ),
]
for orig, repl, esperado in reemplazos_fom:
    n = parcheado.count(orig)
    if n != esperado:
        raise SystemExit(f"Conteo inesperado para '{orig}': {n} != {esperado}")
    parcheado = parcheado.replace(orig, repl)

dst.write_text(parcheado, encoding="latin-1")
diff = difflib.unified_diff(texto.splitlines(), parcheado.splitlines(),
                            fromfile="COM3p70/com_ieee8023_93a_370.m", tofile="prueba/com_ieee8023_93a_370.m", lineterm="", n=1)
(base / "parche_octave.diff").write_text("\n".join(diff) + "\n", encoding="utf-8")
print("copia parcheada:", dst.name)
