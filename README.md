# Interfaz de captura de video con filtros en tiempo real

Implementación de una interfaz gráfica para captura de video en Python y OpenCV, siguiendo un enfoque orientado a objetos, con base en el libro *OpenCV Computer Vision with Python* de Joseph Howse.

## Objetivo

Desarrollar una aplicación que permita capturar video desde una cámara web, mostrarlo en tiempo real y aplicar filtros del capítulo 3, utilizando una estructura orientada a objetos.

## Estructura del proyecto

- `cameo.py`: archivo principal de la aplicación.
- `managers.py`: administración de ventana y captura de video.
- `filters.py`: implementación de filtros en tiempo real.
- `utils.py`: funciones auxiliares para curvas y tablas de búsqueda.
- `requirements.txt`: dependencias del proyecto.

## Descripción

La aplicación está organizada en tres clases principales:

- `WindowManager`: administra la ventana y eventos de teclado.
- `CaptureManager`: administra la captura de frames, capturas de pantalla y grabación de video.
- `Cameo`: coordina el flujo principal de la aplicación y la aplicación de filtros.

## Filtros implementados

- Sin filtro
- Stroke Edges
- Sharpen
- Blur
- Emboss
- Find Edges
- Portra
- Provia
- Velvia
- Cross Process

## Controles

- `Espacio`: guardar captura de pantalla
- `Tab`: iniciar o detener grabación de video
- `F`: cambiar filtro
- `Esc`: salir

## Instalación

```bash
pip install -r requirements.txt