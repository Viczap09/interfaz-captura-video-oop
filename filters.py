"""
filters.py

Implementación de filtros inspirados en el capítulo 3 del libro.

Se incluyen:
- resaltado de bordes,
- filtros por convolución,
- filtros por curvas de color.

La idea del libro es separar los filtros en un módulo reutilizable,
independiente de la aplicación Cameo.
"""

import cv2
import numpy as np
import utils


def stroke_edges(src, dst, blur_ksize=7, edge_ksize=5):
    """
    Resalta bordes oscuros sobre la imagen original.

    Este filtro sigue la lógica presentada en el capítulo 3:
    primero se reduce ruido con medianBlur y después se aplica
    un Laplaciano para remarcar bordes.

    Parameters
    ----------
    src : numpy.ndarray
        Imagen BGR de entrada.
    dst : numpy.ndarray
        Imagen de salida.
    blur_ksize : int, optional
        Tamaño del kernel para desenfoque mediano.
    edge_ksize : int, optional
        Tamaño del kernel del operador Laplaciano.
    """
    if blur_ksize >= 3:
        blurred_src = cv2.medianBlur(src, blur_ksize)
        gray_src = cv2.cvtColor(blurred_src, cv2.COLOR_BGR2GRAY)
    else:
        gray_src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

    gray_src = cv2.Laplacian(gray_src, cv2.CV_8U, ksize=edge_ksize)

    # Se construye una máscara inversa normalizada para oscurecer
    # las zonas de borde y preservar el resto del color.
    normalized_inverse_alpha = (1.0 / 255.0) * (255 - gray_src)

    b, g, r = cv2.split(src)
    b = (b * normalized_inverse_alpha).astype(np.uint8)
    g = (g * normalized_inverse_alpha).astype(np.uint8)
    r = (r * normalized_inverse_alpha).astype(np.uint8)

    cv2.merge((b, g, r), dst)


class VConvolutionFilter:
    """
    Clase base para filtros basados en convolución.

    Attributes
    ----------
    _kernel : numpy.ndarray
        Kernel de convolución.
    """

    def __init__(self, kernel):
        """
        Inicializa el filtro con un kernel.

        Parameters
        ----------
        kernel : numpy.ndarray
            Matriz de pesos de convolución.
        """
        self._kernel = kernel

    def apply(self, src, dst):
        """
        Aplica el kernel a la imagen.

        Parameters
        ----------
        src : numpy.ndarray
            Imagen fuente.
        dst : numpy.ndarray
            Imagen destino.
        """
        cv2.filter2D(src, -1, self._kernel, dst)


class SharpenFilter(VConvolutionFilter):
    """
    Filtro de enfoque con radio de 1 píxel.
    """

    def __init__(self):
        kernel = np.array([
            [-1, -1, -1],
            [-1,  9, -1],
            [-1, -1, -1]
        ], dtype=np.float32)
        super().__init__(kernel)


class FindEdgesFilter(VConvolutionFilter):
    """
    Filtro de detección de bordes mediante convolución.
    """

    def __init__(self):
        kernel = np.array([
            [-1, -1, -1],
            [-1,  8, -1],
            [-1, -1, -1]
        ], dtype=np.float32)
        super().__init__(kernel)


class BlurFilter(VConvolutionFilter):
    """
    Filtro de desenfoque promedio con radio de 2 píxeles.
    """

    def __init__(self):
        kernel = np.array([
            [0.04, 0.04, 0.04, 0.04, 0.04],
            [0.04, 0.04, 0.04, 0.04, 0.04],
            [0.04, 0.04, 0.04, 0.04, 0.04],
            [0.04, 0.04, 0.04, 0.04, 0.04],
            [0.04, 0.04, 0.04, 0.04, 0.04]
        ], dtype=np.float32)
        super().__init__(kernel)


class EmbossFilter(VConvolutionFilter):
    """
    Filtro de relieve (emboss) con radio de 1 píxel.
    """

    def __init__(self):
        kernel = np.array([
            [-2, -1,  0],
            [-1,  1,  1],
            [ 0,  1,  2]
        ], dtype=np.float32)
        super().__init__(kernel)


class VFuncFilter:
    """
    Aplica una sola función a todos los canales de la imagen.
    """

    def __init__(self, v_func=None, dtype=np.uint8):
        """
        Parameters
        ----------
        v_func : function or None
            Función de transformación global.
        dtype : data-type, optional
            Tipo de dato esperado.
        """
        length = np.iinfo(dtype).max + 1
        self._v_lookup_array = utils.crear_arreglo_busqueda(v_func, length)

    def apply(self, src, dst):
        """
        Aplica la transformación al arreglo completo.
        """
        src_flat_view = utils.crear_vista_plana(src)
        dst_flat_view = utils.crear_vista_plana(dst)

        utils.aplicar_arreglo_busqueda(
            self._v_lookup_array,
            src_flat_view,
            dst_flat_view
        )

        dst[:] = dst_flat_view.reshape(src.shape)


class VCurveFilter(VFuncFilter):
    """
    Aplica una curva de transformación a todos los canales.
    """

    def __init__(self, v_points, dtype=np.uint8):
        super().__init__(utils.crear_funcion_curva(v_points), dtype)


class BGRFuncFilter:
    """
    Aplica funciones distintas a cada canal BGR.
    """

    def __init__(
        self,
        v_func=None,
        b_func=None,
        g_func=None,
        r_func=None,
        dtype=np.uint8
    ):
        length = np.iinfo(dtype).max + 1

        self._b_lookup_array = utils.crear_arreglo_busqueda(
            utils.crear_funcion_compuesta(b_func, v_func), length
        )
        self._g_lookup_array = utils.crear_arreglo_busqueda(
            utils.crear_funcion_compuesta(g_func, v_func), length
        )
        self._r_lookup_array = utils.crear_arreglo_busqueda(
            utils.crear_funcion_compuesta(r_func, v_func), length
        )

    def apply(self, src, dst):
        """
        Aplica las LUTs a los canales B, G y R.
        """
        b, g, r = cv2.split(src)

        utils.aplicar_arreglo_busqueda(self._b_lookup_array, b, b)
        utils.aplicar_arreglo_busqueda(self._g_lookup_array, g, g)
        utils.aplicar_arreglo_busqueda(self._r_lookup_array, r, r)

        cv2.merge((b, g, r), dst)


class BGRCurveFilter(BGRFuncFilter):
    """
    Aplica curvas distintas a cada canal BGR.
    """

    def __init__(
        self,
        v_points=None,
        b_points=None,
        g_points=None,
        r_points=None,
        dtype=np.uint8
    ):
        super().__init__(
            utils.crear_funcion_curva(v_points),
            utils.crear_funcion_curva(b_points),
            utils.crear_funcion_curva(g_points),
            utils.crear_funcion_curva(r_points),
            dtype
        )


class BGRPortraCurveFilter(BGRCurveFilter):
    """
    Emula una apariencia tipo película Portra.
    """

    def __init__(self, dtype=np.uint8):
        super().__init__(
            v_points=[(0, 0), (23, 20), (157, 173), (255, 255)],
            b_points=[(0, 0), (41, 46), (231, 228), (255, 255)],
            g_points=[(0, 0), (52, 47), (189, 196), (255, 255)],
            r_points=[(0, 0), (69, 69), (213, 218), (255, 255)],
            dtype=dtype
        )


class BGRProviaCurveFilter(BGRCurveFilter):
    """
    Emula una apariencia tipo película Provia.
    """

    def __init__(self, dtype=np.uint8):
        super().__init__(
            b_points=[(0, 0), (35, 25), (205, 227), (255, 255)],
            g_points=[(0, 0), (27, 21), (196, 207), (255, 255)],
            r_points=[(0, 0), (59, 54), (202, 210), (255, 255)],
            dtype=dtype
        )


class BGRVelviaCurveFilter(BGRCurveFilter):
    """
    Emula una apariencia tipo película Velvia.
    """

    def __init__(self, dtype=np.uint8):
        super().__init__(
            v_points=[(0, 0), (128, 118), (221, 215), (255, 255)],
            b_points=[(0, 0), (25, 21), (122, 153), (165, 206), (255, 255)],
            g_points=[(0, 0), (25, 21), (95, 102), (181, 208), (255, 255)],
            r_points=[(0, 0), (41, 28), (183, 209), (255, 255)],
            dtype=dtype
        )


class BGRCrossProcessCurveFilter(BGRCurveFilter):
    """
    Emula un efecto de cross-processing.
    """

    def __init__(self, dtype=np.uint8):
        super().__init__(
            b_points=[(0, 20), (255, 235)],
            g_points=[(0, 0), (56, 39), (208, 226), (255, 255)],
            r_points=[(0, 0), (56, 22), (211, 255), (255, 255)],
            dtype=dtype
        )