function tf = verLessThan(pkgname, version)
  % Capa de compatibilidad para ejecutar el codigo COM de IEEE 802.3 en GNU Octave.
  % El codigo COM solo consulta verLessThan('matlab', ...) para elegir funciones de
  % graficos segun la version de MATLAB. Para 'matlab' se responde como un MATLAB moderno
  % (no es anterior a la version pedida). Para cualquier otro paquete se delega en Octave.
  % No altera ningun calculo del COM. Adaptacion propia, 02-12-2026.
  if strcmpi(pkgname, 'matlab')
    tf = false;
  else
    tf = compare_versions(pkg('describe', pkgname){1}.version, version, '<');
  end
end
