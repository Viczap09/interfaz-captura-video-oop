"""
cameo.py

Aplicación principal de captura de video en tiempo real.

La implementación sigue la estructura propuesta en el capítulo 2:
- una clase Cameo,
- un WindowManager,
- un CaptureManager.

Además, entre enterFrame() y exitFrame() se insertan filtros
del capítulo 3, tal como sugiere el libro.
"""

import cv2
import filters
from managers import WindowManager, CaptureManager


class Cameo:
    """
    Aplicación principal de captura y filtrado de video.

    Esta clase:
    - inicializa cámara y ventana,
    - mantiene una lista de filtros,
    - ejecuta el ciclo principal,
    - responde a eventos de teclado.
    """

    def __init__(self):
        """
        Inicializa la aplicación.
        """
        self._windowManager = WindowManager("Cameo", self.onKeypress)
        self._captureManager = CaptureManager(
            cv2.VideoCapture(0),
            self._windowManager,
            True
        )

        self._filterIndex = 0

        # Lista de filtros disponibles.
        # Se incluye una opción "sin filtro" y varias del capítulo 3.
        self._filters = [
            ("Sin filtro", None),
            ("Stroke Edges", "stroke"),
            ("Sharpen", filters.SharpenFilter()),
            ("Blur", filters.BlurFilter()),
            ("Emboss", filters.EmbossFilter()),
            ("Find Edges", filters.FindEdgesFilter()),
            ("Portra", filters.BGRPortraCurveFilter()),
            ("Provia", filters.BGRProviaCurveFilter()),
            ("Velvia", filters.BGRVelviaCurveFilter()),
            ("Cross Process", filters.BGRCrossProcessCurveFilter()),
        ]

    def run(self):
        """
        Ejecuta el ciclo principal de la aplicación.
        """
        self._windowManager.createWindow()

        while self._windowManager.isWindowCreated:
            self._captureManager.enterFrame()
            frame = self._captureManager.frame

            if frame is not None:
                # Aquí es exactamente donde el libro propone
                # insertar el procesamiento del frame.
                self._applyCurrentFilter(frame)
                self._drawInterface(frame)

            self._captureManager.exitFrame()
            self._windowManager.processEvents()

        cv2.destroyAllWindows()

    def _applyCurrentFilter(self, frame):
        """
        Aplica el filtro activo al frame actual.

        Parameters
        ----------
        frame : numpy.ndarray
            Frame de video a procesar.
        """
        currentFilter = self._filters[self._filterIndex][1]

        if currentFilter is None:
            return

        if currentFilter == "stroke":
            filters.stroke_edges(frame, frame)
        else:
            currentFilter.apply(frame, frame)

    def _drawInterface(self, frame):
        """
        Dibuja texto informativo sobre la imagen.

        Parameters
        ----------
        frame : numpy.ndarray
            Imagen donde se superpondrá la interfaz.
        """
        filterName = self._filters[self._filterIndex][0]

        cv2.putText(
            frame,
            f"Filtro actual: {filterName}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            frame,
            "ESPACIO: captura | TAB: video mp4 | F: cambiar filtro | ESC: salir",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    def onKeypress(self, keycode):
        """
        Maneja eventos de teclado.

        Controles
        ---------
        space :
            Guarda una captura.
        tab :
            Inicia o detiene la grabación de video.
        f :
            Cambia el filtro.
        escape :
            Cierra la aplicación.

        Parameters
        ----------
        keycode : int
            Código ASCII de la tecla presionada.
        """
        if keycode == 32:  # espacio
            self._captureManager.writeImage("captura.png")
            print("Captura guardada como 'captura.png'.")

        elif keycode == 9:  # tab
            if not self._captureManager.isWritingVideo:
                self._captureManager.startWritingVideo("video_salida.mp4")
                print("Grabación iniciada en 'video_salida.mp4'.")
            else:
                self._captureManager.stopWritingVideo()
                print("Grabación detenida.")

        elif keycode == ord("f") or keycode == ord("F"):
            self._filterIndex = (self._filterIndex + 1) % len(self._filters)
            print(f"Filtro actual: {self._filters[self._filterIndex][0]}")

        elif keycode == 27:  # escape
            self._windowManager.destroyWindow()


if __name__ == "__main__":
    Cameo().run()