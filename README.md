# AutoImageAudio

Aplicación web local con análisis de voz **100% local en GPU (CUDA)** para detectar quién habla en un audio o video mezclado y generar un archivo **XML (Final Cut Pro 7 / `xmeml v4`)** listo para importar en **Adobe Premiere Pro**, colocando el `icono.png` de cada persona en su propia pista de video (`V2`, `V3`, ...) únicamente cuando esa persona habla.

## Características

- **Diarización 100% local sin tokens ni cuentas**: utiliza **Silero VAD (ONNX)** + **WavLM-Base-Plus-SV (`microsoft/wavlm-base-plus-sv`)** en tu GPU NVIDIA (con respaldo automático a CPU).
- **Perfiles de voz guardados**: guarda la huella de voz y el `icono.png` de cada persona para reconocerla automáticamente en futuros proyectos.
- **Línea de tiempo interactiva con vista previa en vivo**: reproduce el audio, escucha muestras aisladas de cada hablante, fusiona hablantes si el clustering separó una misma voz y verifica cómo se encienden los PNG antes de exportar.
- **XML compatible con Adobe Premiere Pro**:
  - Resolución y FPS configurables (`23.976`, `24`, `25`, `29.97`, `30`, `50`, `59.94`, `60`, Full HD, 4K, Vertical, personalizada).
  - Una pista de video por persona (`V2`, `V3`, ...) dejando `V1` libre para tu video principal.
  - Transparencia alfa (`<alphatype>straight</alphatype>`) y rutas `file://localhost/...` en formato Windows para evitar medios desconectados.

## Cómo ejecutar

### Opción 1 (doble clic en Windows)
Haz doble clic en `start.bat`. Se iniciará el servidor local y se abrirá tu navegador en `http://127.0.0.1:8000`.

### Opción 2 (terminal)
```powershell
python run.py
```

## Cómo importar el XML en Adobe Premiere Pro

1. Analiza tu audio/video en la app, asigna un `.png` a cada hablante y haz clic en **Descargar XML para Adobe Premiere Pro**.
2. En Adobe Premiere Pro ve a **Archivo → Importar** (`Ctrl + I`) y selecciona el archivo `.xml`.
3. Se creará una secuencia con las pistas de iconos (`V2`, `V3`, ...). Puedes abrirla directamente o copiar/pegar las pistas sobre tu edición existente.
