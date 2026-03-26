"""
Módulo de utilidades para manejo de curvas y tablas de búsqueda.

Se utilizan para construir filtros basados en transformaciones
de intensidad de píxeles.
"""

import numpy as np

try:
    from scipy.interpolate import interp1d
    SCIPY_DISPONIBLE = True
except ImportError:
    SCIPY_DISPONIBLE = False


def crear_funcion_curva(puntos):
    """
    Genera una función de interpolación a partir de puntos.

    Parameters
    ----------
    puntos : list[(x, y)]
        Puntos de control.

    Returns
    -------
    function
    """
    if puntos is None or len(puntos) < 2:
        return None

    xs, ys = zip(*puntos)
    xs = np.array(xs, dtype=np.float32)
    ys = np.array(ys, dtype=np.float32)

    if SCIPY_DISPONIBLE and len(puntos) >= 4:
        return interp1d(xs, ys, kind='cubic', bounds_error=False, fill_value="extrapolate")

    return lambda x: np.interp(x, xs, ys)


def crear_arreglo_busqueda(funcion, longitud=256):
    """
    Crea una tabla de búsqueda (LUT).
    """
    if funcion is None:
        return None

    tabla = np.empty(longitud, dtype=np.float32)

    for i in range(longitud):
        tabla[i] = np.clip(funcion(i), 0, 255)

    return tabla.astype(np.uint8)


def aplicar_arreglo_busqueda(tabla, origen, destino):
    """
    Aplica LUT a la imagen.
    """
    if tabla is None:
        destino[:] = origen
    else:
        destino[:] = tabla[origen]


def crear_funcion_compuesta(f0, f1):
    """
    Compone funciones.
    """
    if f0 is None:
        return f1
    if f1 is None:
        return f0
    return lambda x: f0(f1(x))


def crear_vista_plana(arr):
    """
    Vista 1D del arreglo.
    """
    return arr.reshape(-1)