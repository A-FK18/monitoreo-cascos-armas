"""Apertura de fuentes de vídeo, grabación y capturas."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def open_source(value: Any, cfg: Dict[str, Any]) -> cv2.VideoCapture:
    """Acepta índice de cámara, archivo local o URL RTSP."""
    if value is None or value == "":
        value = int(cfg.get("camera", {}).get("index", 0))
    elif isinstance(value, str) and value.strip().isdigit() and "rtsp" not in value.lower():
        value = int(value.strip())

    cap = cv2.VideoCapture(value)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la fuente: {value!r}")

    if isinstance(value, int):
        cam = cfg.get("camera", {})
        w, h = int(cam.get("width", 640)), int(cam.get("height", 480))
        if w:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        if h:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    return cap


def source_fps(cap: cv2.VideoCapture, fallback: float = 25.0) -> float:
    fps = cap.get(cv2.CAP_PROP_FPS)
    return float(fps) if fps and 0 < fps < 240 else fallback


class VideoRecorder:
    """VideoWriter que se inicializa con el primer frame (conoce el tamaño real)."""

    def __init__(self, path: str, fps: float = 25.0):
        self.path = Path(path)
        self.fps = fps
        self._writer: Optional[cv2.VideoWriter] = None

    def write(self, frame: np.ndarray) -> None:
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            h, w = frame.shape[:2]
            self._writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h)
            )
            if not self._writer.isOpened():
                raise RuntimeError(f"No se pudo crear el vídeo: {self.path}")
        self._writer.write(frame)

    def release(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None


def snapshot(frame: np.ndarray, carpeta: str) -> str:
    destino = Path(carpeta) / f"captura_{stamp()}.jpg"
    destino.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(destino), frame)
    return str(destino)
