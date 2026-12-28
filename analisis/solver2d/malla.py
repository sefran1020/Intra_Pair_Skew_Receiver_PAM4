"""Generación de malla triangular graduada y conforme para striplines diferenciales 2D.

Se discretiza el semidominio derecho por simetría (x >= 0, y in [0, H]), donde la pista
ocupa x in [s/2, s/2 + w] e y in [h1, h1 + t]. Los nodos se concentran hacia las aristas y
esquinas del conductor y hacia los planos de referencia mediante mapeo hiperbólico suave.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class GeometriaStripline:
    """Geometría transversal de una línea stripline diferencial acoplada en PCB."""

    w: float
    s: float
    t: float
    h1: float
    h2: float
    d_lat: float | None = None
    w_gnd: float | None = None
    t_gnd: float | None = None

    def __post_init__(self) -> None:
        for nombre in ("w", "s", "t", "h1", "h2"):
            if getattr(self, nombre) <= 0.0:
                raise ValueError(f"El parámetro geométrico '{nombre}' debe ser positivo.")
        if self.d_lat is not None and self.d_lat <= 0.0:
            raise ValueError("'d_lat' debe ser positivo.")

    @property
    def altura_total(self) -> float:
        return self.h1 + self.t + self.h2

    @property
    def d_lateral(self) -> float:
        return 6.0 * self.altura_total if self.d_lat is None else self.d_lat

    @property
    def x_pista_izq(self) -> float:
        return 0.5 * self.s

    @property
    def x_pista_der(self) -> float:
        return 0.5 * self.s + self.w

    @property
    def x_max(self) -> float:
        return self.x_pista_der + self.d_lateral

    @property
    def y_pista_inf(self) -> float:
        return self.h1

    @property
    def y_pista_sup(self) -> float:
        return self.h1 + self.t

    @property
    def ancho_plano_gnd(self) -> float:
        return 2.0 * self.x_max if self.w_gnd is None else self.w_gnd

    @property
    def espesor_plano_gnd(self) -> float:
        return self.t if self.t_gnd is None else self.t_gnd


@dataclass(frozen=True)
class Malla2D:
    """Malla triangular P1 en el semidominio derecho de la sección transversal."""

    nodos: np.ndarray            # (N, 2) coordenadas [m]
    triangulos: np.ndarray       # (M, 3) índices de nodos
    regiones: np.ndarray         # (M,) id de región por triángulo (0=diel, 1..6=ERD)
    nx: int
    ny: int
    xs: np.ndarray               # (nx,) coordenadas únicas en x
    ys: np.ndarray               # (ny,) coordenadas únicas en y
    nodos_pista: np.ndarray      # bool (N,) Dirichlet phi = 1
    nodos_gnd_inf: np.ndarray    # bool (N,) y = 0
    nodos_gnd_sup: np.ndarray    # bool (N,) y = H
    nodos_pared_lat: np.ndarray  # bool (N,) x = x_max
    nodos_simetria: np.ndarray   # bool (N,) x = 0 (Dirichlet 0 en modo impar; Neumann en par)
    geometria: GeometriaStripline
    capas_erd: float | None = None

    @property
    def n_nodos(self) -> int:
        return int(self.nodos.shape[0])

    @property
    def n_triangulos(self) -> int:
        return int(self.triangulos.shape[0])


def _segmento_graduado(
    a: float,
    b: float,
    n: int,
    lado: str = "ambos",
    beta: float = 2.2,
) -> np.ndarray:
    """Genera n+1 coordenadas en [a, b] concentradas hacia los extremos indicados."""
    if n < 1:
        raise ValueError("El número de divisiones debe ser >= 1.")
    u = np.linspace(0.0, 1.0, n + 1)
    if beta <= 1e-9 or n == 1:
        t = u
    elif lado == "inicio":
        t = 1.0 - np.tanh(beta * (1.0 - u)) / np.tanh(beta)
    elif lado == "fin":
        t = np.tanh(beta * u) / np.tanh(beta)
    elif lado == "ambos":
        t = 0.5 * (1.0 + np.tanh(beta * (2.0 * u - 1.0)) / np.tanh(beta))
    elif lado == "uniforme":
        t = u
    else:
        raise ValueError(f"Tipo de graduación desconocido: {lado}")
    coords = a + (b - a) * t
    coords[0] = a
    coords[-1] = b
    return coords


def _unir_segmentos(segmentos: list[np.ndarray]) -> np.ndarray:
    """Concatena segmentos compartiendo extremos sin duplicados numéricos."""
    partes = [segmentos[0]]
    for seg in segmentos[1:]:
        partes.append(seg[1:])
    return np.concatenate(partes)


def _divisiones_por_nivel(nivel_malla: int) -> dict[str, int]:
    """Escala el número de divisiones por subintervalo ~ 1.5x por nivel.

    Nivel 1 (~1 200 nodos) hasta Nivel 6 (~120 000 nodos) para evaluar convergencia
    hasta superar los 100 000 puntos de CST Learning Edition.
    """
    if nivel_malla < 1:
        raise ValueError("nivel_malla debe ser >= 1.")
    escala = 1.58 ** (nivel_malla - 1)
    return {
        "nx_gap": max(4, int(round(10 * escala))),
        "nx_w": max(6, int(round(14 * escala))),
        "nx_lat": max(6, int(round(14 * escala))),
        "ny_h1": max(6, int(round(14 * escala))),
        "ny_t": max(3, int(round(6 * escala))),
        "ny_h2": max(6, int(round(14 * escala))),
    }


def generar_malla_semidominio(
    geom: GeometriaStripline,
    nivel_malla: int = 3,
    grading: float = 2.8,
    capas_erd: float | None = None,
    incluir_lados_erd: bool = False,
) -> Malla2D:
    """Construye una malla triangular P1 conforme al contorno del conductor.

    Si ``capas_erd`` (> 0) se especifica, inserta subcapas explícitas de espesor
    ``capas_erd`` sobre las cuatro interfaces horizontales (planos de referencia y caras
    superior/inferior de la pista, siguiendo a Koledintseva et al., 2015), y opcionalmente
    sobre las paredes laterales si ``incluir_lados_erd=True``.
    """
    divs = _divisiones_por_nivel(nivel_malla)
    x1, x2, xmax = geom.x_pista_izq, geom.x_pista_der, geom.x_max
    y1, y2, ymax = geom.y_pista_inf, geom.y_pista_sup, geom.altura_total

    if capas_erd is None or capas_erd <= 0.0:
        sx_gap = _segmento_graduado(0.0, x1, divs["nx_gap"], lado="fin", beta=grading)
        sx_w = _segmento_graduado(x1, x2, divs["nx_w"], lado="ambos", beta=grading)
        sx_lat = _segmento_graduado(x2, xmax, divs["nx_lat"], lado="inicio", beta=grading)
        xs = _unir_segmentos([sx_gap, sx_w, sx_lat])

        sy_h1 = _segmento_graduado(0.0, y1, divs["ny_h1"], lado="ambos", beta=grading)
        sy_t = _segmento_graduado(y1, y2, divs["ny_t"], lado="ambos", beta=grading * 0.85)
        sy_h2 = _segmento_graduado(y2, ymax, divs["ny_h2"], lado="ambos", beta=grading)
        ys = _unir_segmentos([sy_h1, sy_t, sy_h2])
        tr = None
    else:
        tr = float(capas_erd)
        if tr >= min(geom.h1, geom.h2) / 3.0:
            raise ValueError("El espesor de capa ERD es demasiado grande para la geometría.")
        n_erd = max(2, min(4, nivel_malla))
        if incluir_lados_erd:
            if tr >= x1 * 0.8 or tr >= geom.d_lateral * 0.5:
                raise ValueError("El espesor de capa ERD lateral excede la geometría.")
            sx_gap_a = _segmento_graduado(0.0, x1 - tr, max(3, divs["nx_gap"] - n_erd), lado="fin", beta=grading * 0.8)
            sx_gap_b = _segmento_graduado(x1 - tr, x1, n_erd, lado="uniforme")
            sx_w = _segmento_graduado(x1, x2, divs["nx_w"], lado="ambos", beta=grading)
            sx_lat_a = _segmento_graduado(x2, x2 + tr, n_erd, lado="uniforme")
            sx_lat_b = _segmento_graduado(x2 + tr, xmax, max(4, divs["nx_lat"] - n_erd), lado="inicio", beta=grading * 0.8)
            xs = _unir_segmentos([sx_gap_a, sx_gap_b, sx_w, sx_lat_a, sx_lat_b])
        else:
            sx_gap = _segmento_graduado(0.0, x1, divs["nx_gap"], lado="fin", beta=grading)
            sx_w = _segmento_graduado(x1, x2, divs["nx_w"], lado="ambos", beta=grading)
            sx_lat = _segmento_graduado(x2, xmax, divs["nx_lat"], lado="inicio", beta=grading)
            xs = _unir_segmentos([sx_gap, sx_w, sx_lat])

        sy_g1 = _segmento_graduado(0.0, tr, n_erd, lado="uniforme")
        sy_h1_m = _segmento_graduado(tr, y1 - tr, max(4, divs["ny_h1"] - 2 * n_erd), lado="ambos", beta=grading * 0.7)
        sy_b1 = _segmento_graduado(y1 - tr, y1, n_erd, lado="uniforme")
        sy_t = _segmento_graduado(y1, y2, divs["ny_t"], lado="ambos", beta=grading * 0.85)
        sy_b2 = _segmento_graduado(y2, y2 + tr, n_erd, lado="uniforme")
        sy_h2_m = _segmento_graduado(y2 + tr, ymax - tr, max(4, divs["ny_h2"] - 2 * n_erd), lado="ambos", beta=grading * 0.7)
        sy_g2 = _segmento_graduado(ymax - tr, ymax, n_erd, lado="uniforme")
        ys = _unir_segmentos([sy_g1, sy_h1_m, sy_b1, sy_t, sy_b2, sy_h2_m, sy_g2])

    return construir_malla_desde_ejes(xs, ys, geom, capas_erd=tr, incluir_lados_erd=incluir_lados_erd)


def construir_malla_desde_ejes(
    xs: np.ndarray,
    ys: np.ndarray,
    geom: GeometriaStripline,
    capas_erd: float | None = None,
    incluir_lados_erd: bool = False,
) -> Malla2D:
    """Construye la triangulación P1 sobre la rejilla tensorial (xs, ys) excluyendo el cobre."""
    nx, ny = len(xs), len(ys)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    nodos = np.column_stack([xx.ravel(), yy.ravel()])

    # Índices de celdas (ix in 0..nx-2, iy in 0..ny-2)
    ix = np.arange(nx - 1)[:, None]
    iy = np.arange(ny - 1)[None, :]

    xc = 0.5 * (xs[:-1] + xs[1:])[:, None]
    yc = 0.5 * (ys[:-1] + ys[1:])[None, :]

    x1, x2 = geom.x_pista_izq, geom.x_pista_der
    y1, y2, ymax = geom.y_pista_inf, geom.y_pista_sup, geom.altura_total

    tol = 1e-12 * max(ymax, x2)
    en_cobre = (xc > x1 + tol) & (xc < x2 - tol) & (yc > y1 + tol) & (yc < y2 - tol)
    celdas_activas = ~en_cobre

    # Nodos de cada celda (i, j) -> idx = i * ny + j
    n00 = ix * ny + iy
    n10 = (ix + 1) * ny + iy
    n01 = ix * ny + (iy + 1)
    n11 = (ix + 1) * ny + (iy + 1)

    # Alternar la diagonal según cuadrante respecto al centro de la pista para simetría
    x_mid = 0.5 * (x1 + x2)
    y_mid = 0.5 * (y1 + y2)
    diag_pos = (xc - x_mid) * (yc - y_mid) >= 0.0

    m00 = n00[celdas_activas]
    m10 = n10[celdas_activas]
    m01 = n01[celdas_activas]
    m11 = n11[celdas_activas]
    d_act = diag_pos[celdas_activas]

    t1 = np.where(d_act[:, None], np.column_stack([m00, m10, m11]), np.column_stack([m00, m10, m01]))
    t2 = np.where(d_act[:, None], np.column_stack([m00, m11, m01]), np.column_stack([m10, m11, m01]))
    triangulos = np.vstack([t1, t2])

    # Asignación de región por centroide de celda
    reg_celda = np.zeros((nx - 1, ny - 1), dtype=np.int32)
    if capas_erd is not None and capas_erd > 0.0:
        tr = float(capas_erd)
        en_erd_gnd_inf = yc < tr - tol
        en_erd_gnd_sup = yc > ymax - tr + tol
        en_erd_tr_bot = (xc > x1 + tol) & (xc < x2 - tol) & (yc > y1 - tr + tol) & (yc < y1 - tol)
        en_erd_tr_top = (xc > x1 + tol) & (xc < x2 - tol) & (yc > y2 + tol) & (yc < y2 + tr - tol)
        reg_celda[np.broadcast_to(en_erd_gnd_inf, reg_celda.shape)] = 1
        reg_celda[np.broadcast_to(en_erd_gnd_sup, reg_celda.shape)] = 2
        reg_celda[en_erd_tr_bot] = 3
        reg_celda[en_erd_tr_top] = 4
        if incluir_lados_erd:
            en_erd_tr_izq = (xc > x1 - tr + tol) & (xc < x1 - tol) & (yc > y1 + tol) & (yc < y2 - tol)
            en_erd_tr_der = (xc > x2 + tol) & (xc < x2 + tr - tol) & (yc > y1 + tol) & (yc < y2 - tol)
            reg_celda[en_erd_tr_izq] = 5
            reg_celda[en_erd_tr_der] = 6

    reg_act = reg_celda[celdas_activas]
    regiones = np.concatenate([reg_act, reg_act])

    px = nodos[:, 0]
    py = nodos[:, 1]
    nodos_pista = (px >= x1 - tol) & (px <= x2 + tol) & (py >= y1 - tol) & (py <= y2 + tol)
    nodos_gnd_inf = np.abs(py) <= tol
    nodos_gnd_sup = np.abs(py - ymax) <= tol
    nodos_pared_lat = np.abs(px - geom.x_max) <= tol
    nodos_simetria = np.abs(px) <= tol

    return Malla2D(
        nodos=nodos,
        triangulos=triangulos,
        regiones=regiones,
        nx=nx,
        ny=ny,
        xs=xs,
        ys=ys,
        nodos_pista=nodos_pista,
        nodos_gnd_inf=nodos_gnd_inf,
        nodos_gnd_sup=nodos_gnd_sup,
        nodos_pared_lat=nodos_pared_lat,
        nodos_simetria=nodos_simetria,
        geometria=geom,
        capas_erd=capas_erd,
    )
