"""Version web para Streamlit Community Cloud.

Ejecutar en local:
    .venv\\Scripts\\python.exe -m streamlit run streamlit_app.py

Publicar:
    Streamlit Community Cloud -> New app -> elegir este archivo.

Usa los pesos congelados de config_prueba.yaml. No necesita clave de RoboFlow.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np
from PIL import Image
import streamlit as st

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = os.environ.get("MONITOREO_CONFIG", str(ROOT / "config_prueba.yaml"))


@st.cache_resource(show_spinner="Cargando modelos...")
def cargar_pipeline(config_path: str):
    from src.config import load_config
    from src.pipeline import ProcessingPipeline

    cfg = load_config(config_path)
    return ProcessingPipeline(cfg, load_custom=True)


def _settings(
    conf_coco: float,
    conf_pose: float,
    conf_casco: float,
    conf_armas: float,
    detect_helmets: bool,
    detect_weapons: bool,
    detect_aggression: bool,
    show_skeleton: bool,
    show_helmets: bool,
    show_weapons: bool,
    show_motos: bool,
    show_aggression: bool,
    show_hud: bool,
):
    from src.types import FrameSettings

    return FrameSettings(
        conf_coco=conf_coco,
        conf_pose=conf_pose,
        conf_casco=conf_casco,
        conf_armas=conf_armas,
        detect_helmets=detect_helmets,
        detect_weapons=detect_weapons,
        detect_aggression=detect_aggression,
        show_skeleton=show_skeleton,
        show_helmets=show_helmets,
        show_weapons=show_weapons,
        show_motos=show_motos,
        show_aggression=show_aggression,
        show_hud=show_hud,
    )


def _box(box) -> list[float]:
    return [round(float(v), 1) for v in box]


def _resumen(res) -> Dict[str, Any]:
    return {
        "infraccion": bool(res.infraccion),
        "conteos": {k: int(v) for k, v in res.counts.items()},
        "personas": [
            {
                "id": int(p.track_id),
                "casco": p.helmet,
                "confianza": round(float(p.conf), 3),
                "caja": _box(p.box),
            }
            for p in res.persons
        ],
        "cascos": [
            {"clase": d.name, "confianza": round(float(d.conf), 3), "caja": _box(d.box)}
            for d in res.cascos
        ],
        "sin_casco": [
            {"clase": d.name, "confianza": round(float(d.conf), 3), "caja": _box(d.box)}
            for d in res.sin_cascos
        ],
        "armas": [
            {
                "tipo": a.tipo,
                "clase": a.name,
                "confianza": round(float(a.conf), 3),
                "persona": a.person_id,
                "caja": _box(a.box),
            }
            for a in res.weapons
        ],
        "motos": [
            {
                "pasajeros": int(m.pasajeros),
                "con_casco": int(m.con_casco),
                "sin_casco": int(m.sin_casco),
                "infraccion": bool(m.infraccion),
                "caja": _box(m.box),
            }
            for m in res.motos
        ],
        "gestos": [
            {
                "tipo": e.kind,
                "confianza": round(float(e.conf), 3),
                "personas": [int(x) for x in e.person_ids],
                "detalle": e.detail,
                "caja": _box(e.box),
            }
            for e in res.aggression
        ],
    }


def _max_side() -> int:
    """Lee MAX_SIDE del entorno o de los secrets de Streamlit Cloud."""
    valor = os.environ.get("MAX_SIDE")
    if valor is None:
        try:
            valor = st.secrets.get("MAX_SIDE")
        except Exception:
            valor = None
    try:
        return max(320, int(valor)) if valor else 960
    except (TypeError, ValueError):
        return 960


def analizar_imagen(imagen_rgb: np.ndarray, ajustes) -> tuple[np.ndarray, Dict[str, Any]]:
    pipeline = cargar_pipeline(CONFIG_PATH)

    if imagen_rgb.ndim == 2:
        frame = cv2.cvtColor(imagen_rgb, cv2.COLOR_GRAY2BGR)
    elif imagen_rgb.shape[2] == 4:
        frame = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGBA2BGR)
    else:
        frame = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2BGR)

    max_side = _max_side()
    alto, ancho = frame.shape[:2]
    if max(alto, ancho) > max_side:
        escala = max_side / float(max(alto, ancho))
        frame = cv2.resize(
            frame,
            (max(1, int(ancho * escala)), max(1, int(alto * escala))),
            interpolation=cv2.INTER_AREA,
        )

    pipeline.detector.reset()
    pipeline._last_t = 0.0
    pipeline._fps = 0.0
    salida, resultado = pipeline.process(frame, 1.0 / 30.0, ajustes)
    return cv2.cvtColor(salida, cv2.COLOR_BGR2RGB), _resumen(resultado)


def _cargar_ejemplo(nombre: str) -> np.ndarray | None:
    carpeta = ROOT / "data" / "ejemplos"
    ruta = carpeta / nombre
    if not ruta.exists():
        return None
    return np.array(Image.open(ruta).convert("RGB"))


def main() -> None:
    st.set_page_config(
        page_title="Monitoreo de cascos y armas",
        page_icon="🦺",
        layout="wide",
    )

    st.title("Monitoreo de cascos y armas")
    st.caption(
        "Sube una imagen o toma una foto con la cámara. El sistema detecta personas, "
        "motos, cascos, armas y gestos agresivos. Versión web de demostración."
    )

    with st.sidebar:
        st.header("Ajustes de detección")
        conf_coco = st.slider("Confianza COCO / motos", 0.05, 0.90, 0.35, 0.05)
        conf_pose = st.slider("Confianza pose / personas", 0.05, 0.90, 0.35, 0.05)
        conf_casco = st.slider("Confianza cascos", 0.05, 0.90, 0.25, 0.05)
        conf_armas = st.slider("Confianza armas", 0.05, 0.90, 0.40, 0.05)

        st.subheader("Detección")
        detect_helmets = st.checkbox("Cascos", value=True)
        detect_weapons = st.checkbox("Armas", value=True)
        detect_aggression = st.checkbox("Gestos agresivos", value=True)

        st.subheader("Visualización")
        show_skeleton = st.checkbox("Esqueleto", value=True)
        show_helmets = st.checkbox("Cajas de cascos", value=True)
        show_weapons = st.checkbox("Cajas de armas", value=True)
        show_motos = st.checkbox("Motos", value=True)
        show_aggression = st.checkbox("Alertas", value=True)
        show_hud = st.checkbox("Resumen en imagen", value=True)

        st.divider()
        ejemplo = st.selectbox(
            "Imagen de ejemplo",
            ["Ninguno"] + sorted(p.name for p in (ROOT / "data" / "ejemplos").glob("*.jpg")),
        )
        st.caption(
            "Modelos: casco 40/40 (mAP50 0.8003) y armas 40/40 "
            "(mAP50 0.67714). Pesos congelados, sin clave de RoboFlow."
        )

    col_entrada, col_resultado = st.columns(2)

    with col_entrada:
        modo = st.radio("Entrada", ["Subir imagen", "Cámara"], horizontal=True)
        imagen_rgb = None

        if modo == "Subir imagen":
            archivo = st.file_uploader(
                "Selecciona una imagen",
                type=["jpg", "jpeg", "png", "webp", "bmp"],
            )
            if archivo is not None:
                archivo.seek(0)
                imagen_rgb = np.array(Image.open(archivo).convert("RGB"))
        else:
            foto = st.camera_input("Toma una foto")
            if foto is not None:
                foto.seek(0)
                imagen_rgb = np.array(Image.open(foto).convert("RGB"))

        if imagen_rgb is None and ejemplo != "Ninguno":
            imagen_rgb = _cargar_ejemplo(ejemplo)

        if imagen_rgb is not None:
            st.image(imagen_rgb, caption="Entrada", width="stretch")
        else:
            st.info("Sube una imagen, toma una foto o elige un ejemplo.")

    with col_resultado:
        if imagen_rgb is None:
            st.info("El resultado aparecerá aquí.")
            return

        ajustes = _settings(
            conf_coco,
            conf_pose,
            conf_casco,
            conf_armas,
            detect_helmets,
            detect_weapons,
            detect_aggression,
            show_skeleton,
            show_helmets,
            show_weapons,
            show_motos,
            show_aggression,
            show_hud,
        )

        with st.spinner("Analizando imagen..."):
            try:
                salida, data = analizar_imagen(imagen_rgb, ajustes)
            except Exception as exc:
                st.error(f"No se pudo analizar: {type(exc).__name__}: {exc}")
                return

        st.image(salida, caption="Resultado", width="stretch")

        c = data["conteos"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Personas", c.get("personas", 0))
        m2.metric("Motos", c.get("motos", 0))
        m3.metric("Cascos", c.get("cascos", 0))
        m4.metric("Sin casco", c.get("sin_casco", 0))

        m5, m6, m7, m8 = st.columns(4)
        m5.metric("Armas blancas", c.get("armas_blancas", 0))
        m6.metric("Armas de fuego", c.get("armas_fuego", 0))
        m7.metric("Gestos", c.get("gestos", 0))
        m8.metric("Infracción", "Sí" if data["infraccion"] else "No")

        st.caption(
            "Las armas se muestran cuando el sistema puede asociarlas a una persona "
            "detectada en la imagen."
        )

        with st.expander("Detecciones completas (JSON)"):
            st.json(data)

    st.divider()
    st.caption(
        "Privacidad: la imagen se procesa en el servidor de Streamlit. "
        "Si la app es pública, no subas material sensible."
    )


if __name__ == "__main__":
    main()
