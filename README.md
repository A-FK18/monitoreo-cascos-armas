# Monitoreo de cascos y armas

Aplicación web del sistema de monitoreo. Detecta personas, motos, cascos, armas
blancas/de fuego y gestos agresivos sobre una **imagen subida** o una **foto
tomada con la cámara del navegador**.

Hecha con Streamlit y los pesos finales del proyecto (40/40). No usa Tkinter,
no necesita la clave de RoboFlow y no incluye ningún archivo `.env`.

## Modelos incluidos

| Modelo | Épocas | mAP50 | mAP50-95 |
|---|---|---|---|
| Casco | 40/40 | 0.8003 | 0.37721 |
| Armas | 40/40 | 0.67714 | 0.49927 |

También usa `yolov8n.pt` (COCO) para motos y `yolov8n-pose.pt` para personas y
esqueleto. Las rutas están congeladas en `config_prueba.yaml`.

## Ejecutar en local

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Abre `http://localhost:8501`.

## Publicar gratis en Streamlit Community Cloud

1. Crea una cuenta en https://github.com (si no tienes).
2. Crea un repositorio, por ejemplo `monitoreo-cascos-armas`.
3. Sube **el contenido de esta carpeta** al repositorio (no la carpeta padre).
4. Entra a https://share.streamlit.io y conéctate con GitHub.
5. Pulsa **Create app** y elige:
   - Repository: `TU_USUARIO/monitoreo-cascos-armas`
   - Branch: `main`
   - Main file path: `streamlit_app.py`
   - Advanced settings -> Python: **3.11**
6. Pulsa **Deploy**. El primer build tarda varios minutos.
7. La URL queda parecida a:

   ```text
   https://monitoreo-cascos-armas.streamlit.app
   ```

## Notas

- El plan gratuito duerme la app tras un tiempo sin uso. La primera visita
  puede tardar en despertar.
- La app procesa las imágenes en el servidor de Streamlit. Si publicas la URL,
  cualquiera puede subir imágenes. No subas material sensible.
- No se incluye la clave de RoboFlow porque la inferencia usa pesos locales.
- La detección es sobre una imagen o una foto, no video en vivo continuo.
  Para video en vivo haría falta WebRTC y un servidor con más recursos.
- Ultralytics YOLOv8 usa licencia AGPL-3.0. Revísala si el sitio será público.
