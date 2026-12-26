# VisionStab (sin root)

App Android independiente que estabiliza el ultimo video de la galeria
sin necesidad de root ni giroscopio, con un pipeline de dos pasadas
estilo ffmpeg vidstab:

1. Deteccion: decodifica el video y estima el movimiento dominante
   (traslacion + rotacion) cuadro a cuadro.
2. Suavizado no causal de la trayectoria completa (gaussiana).
3. Render: recodifica aplicando la compensacion por cuadro con zoom
   optimo, copiando el audio AAC original.

El resultado se guarda en Movies/VisionStab como VID_estabilizado_*.mp4.

La version en vivo por inyeccion en apps de camara (LSPosed/Vector,
requiere root) vive en el repo visionstab-lsposed.
