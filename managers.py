"""
managers.py

Implementa las clases de alto nivel para manejar:
- la captura de video,
- la vista previa en ventana,
- el guardado de imágenes,
- la grabación de video.

Esta estructura sigue directamente la idea del capítulo 2:
usar CaptureManager y WindowManager para abstraer entrada/salida
de manera orientada a objetos.
"""

import cv2
import numpy as np
import time


class CaptureManager:
    """
    Abstracción de una fuente de captura de video.

    Esta clase administra:
    - entrada de frames desde la cámara,
    - vista previa en ventana,
    - captura de imágenes,
    - grabación de video.

    El patrón correcto de uso es:
        enterFrame()
        frame
        ... procesar frame ...
        exitFrame()

    Attributes
    ----------
    previewWindowManager : WindowManager or None
        Ventana de vista previa.
    shouldMirrorPreview : bool
        Indica si la vista previa debe verse como espejo.
    """

    def __init__(self, capture, previewWindowManager=None, shouldMirrorPreview=False):
        """
        Inicializa el gestor de captura.

        Parameters
        ----------
        capture : cv2.VideoCapture
            Objeto de captura de OpenCV.
        previewWindowManager : WindowManager or None, optional
            Ventana asociada para vista previa.
        shouldMirrorPreview : bool, optional
            Si es True, la vista previa se muestra espejada.
        """
        self.previewWindowManager = previewWindowManager
        self.shouldMirrorPreview = shouldMirrorPreview

        self._capture = capture
        self._channel = 0
        self._enteredFrame = False
        self._frame = None

        self._imageFilename = None
        self._videoFilename = None
        self._videoEncoding = None
        self._videoWriter = None

        self._startTime = None
        self._framesElapsed = 0
        self._fpsEstimate = None

    @property
    def channel(self):
        """
        int: Canal actual de captura.
        """
        return self._channel

    @channel.setter
    def channel(self, value):
        """
        Cambia el canal de captura.

        Parameters
        ----------
        value : int
            Nuevo canal.
        """
        if self._channel != value:
            self._channel = value
            self._frame = None

    @property
    def frame(self):
        """
        numpy.ndarray or None: Frame actual.

        El frame se recupera bajo demanda después de enterFrame().
        """
        if self._enteredFrame and self._frame is None:
            success, retrieved_frame = self._capture.retrieve()
            if success:
                self._frame = retrieved_frame
        return self._frame

    @property
    def isWritingImage(self):
        """
        bool: True si hay una imagen pendiente de guardarse.
        """
        return self._imageFilename is not None

    @property
    def isWritingVideo(self):
        """
        bool: True si se está grabando video.
        """
        return self._videoFilename is not None

    def enterFrame(self):
        """
        Captura el siguiente frame.

        Raises
        ------
        AssertionError
            Si se llama dos veces seguidas sin exitFrame().
        """
        assert not self._enteredFrame, (
            "La llamada anterior a enterFrame() no tuvo su exitFrame()."
        )

        if self._capture is not None:
            self._enteredFrame = self._capture.grab()

    def exitFrame(self):
        """
        Finaliza el procesamiento del frame actual.

        Realiza:
        - estimación de fps,
        - vista previa,
        - guardado de imagen,
        - escritura de video,
        - liberación del frame.
        """
        if self.frame is None:
            self._enteredFrame = False
            return

        # Estimar FPS de forma progresiva cuando la cámara no lo reporta.
        if self._framesElapsed == 0:
            self._startTime = time.time()
        else:
            timeElapsed = time.time() - self._startTime
            if timeElapsed > 0:
                self._fpsEstimate = self._framesElapsed / timeElapsed

        self._framesElapsed += 1

        # Mostrar vista previa.
        if self.previewWindowManager is not None:
            if self.shouldMirrorPreview:
                mirroredFrame = np.fliplr(self._frame).copy()
                self.previewWindowManager.show(mirroredFrame)
            else:
                self.previewWindowManager.show(self._frame)

        # Guardar imagen pendiente.
        if self.isWritingImage:
            cv2.imwrite(self._imageFilename, self._frame)
            self._imageFilename = None

        # Escribir video pendiente.
        self._writeVideoFrame()

        # Liberar frame actual.
        self._frame = None
        self._enteredFrame = False

    def writeImage(self, filename):
        """
        Programa el guardado del siguiente frame como imagen.

        Parameters
        ----------
        filename : str
            Nombre del archivo de salida.
        """
        self._imageFilename = filename

    def startWritingVideo(self, filename, encoding=None):
        """
        Inicia la grabación de video.

        Parameters
        ----------
        filename : str
            Nombre del archivo de video. Para esta práctica será .mp4
        encoding : int or None, optional
            FOURCC. Si no se especifica, se intenta usar mp4v.
        """
        self._videoFilename = filename
        self._videoEncoding = encoding or cv2.VideoWriter_fourcc(*"mp4v")

    def stopWritingVideo(self):
        """
        Detiene la grabación de video y libera el escritor.
        """
        self._videoFilename = None
        self._videoEncoding = None

        if self._videoWriter is not None:
            self._videoWriter.release()

        self._videoWriter = None

    def _writeVideoFrame(self):
        """
        Escribe el frame actual al archivo de video.

        Si la cámara no reporta fps válidos, usa una estimación acumulada.
        """
        if not self.isWritingVideo:
            return

        if self._videoWriter is None:
            fps = self._capture.get(cv2.CAP_PROP_FPS)

            if fps <= 0.0:
                # Como en el libro, esperamos varios frames para
                # estabilizar la estimación de fps.
                if self._framesElapsed < 20:
                    return
                fps = self._fpsEstimate if self._fpsEstimate is not None else 30.0

            size = (
                int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            )

            # Se intenta crear el archivo MP4 con mp4v.
            # Es uno de los codecs más comunes para contenedor .mp4.
            self._videoWriter = cv2.VideoWriter(
                self._videoFilename,
                self._videoEncoding,
                fps,
                size
            )

            # Si por alguna razón el codec mp4v no es aceptado por el sistema,
            # intentamos una alternativa frecuente.
            if not self._videoWriter.isOpened():
                self._videoEncoding = cv2.VideoWriter_fourcc(*"avc1")
                self._videoWriter = cv2.VideoWriter(
                    self._videoFilename,
                    self._videoEncoding,
                    fps,
                    size
                )

        if self._videoWriter is not None and self._videoWriter.isOpened():
            self._videoWriter.write(self._frame)


class WindowManager:
    """
    Abstracción de una ventana de OpenCV y del manejo de teclado.

    Attributes
    ----------
    keypressCallback : function or None
        Función que recibe el código ASCII de la tecla presionada.
    """

    def __init__(self, windowName, keypressCallback=None):
        """
        Inicializa la ventana.

        Parameters
        ----------
        windowName : str
            Nombre de la ventana.
        keypressCallback : function or None, optional
            Función callback para teclado.
        """
        self.keypressCallback = keypressCallback
        self._windowName = windowName
        self._isWindowCreated = False

    @property
    def isWindowCreated(self):
        """
        bool: True si la ventana está activa.
        """
        return self._isWindowCreated

    def createWindow(self):
        """
        Crea la ventana de OpenCV.
        """
        cv2.namedWindow(self._windowName)
        self._isWindowCreated = True

    def show(self, frame):
        """
        Muestra un frame en la ventana.

        Parameters
        ----------
        frame : numpy.ndarray
            Imagen a mostrar.
        """
        cv2.imshow(self._windowName, frame)

    def destroyWindow(self):
        """
        Cierra la ventana.
        """
        cv2.destroyWindow(self._windowName)
        self._isWindowCreated = False

    def processEvents(self):
        """
        Procesa eventos de teclado.

        OpenCV actualiza sus ventanas cuando se llama a waitKey(),
        y también capta teclado por este medio.
        """
        keycode = cv2.waitKey(1)

        if self.keypressCallback is not None and keycode != -1:
            # Se conservan solo los 8 bits bajos para obtener
            # el código ASCII de la tecla.
            keycode &= 0xFF
            self.keypressCallback(keycode)