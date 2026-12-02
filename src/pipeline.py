"""Orquestación: detección → dibujo → registro → grabación."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from .config import settings_from_config
from .csv_writer import EventLogger
from .detection import Detector
from .drawing import render
from .media import VideoRecorder, open_source, source_fps, stamp
from .models import ModelBundle
from .types import AnalysisResult, FrameSettings


class ProcessingPipeline:
    def __init__(self, cfg: Dict[str, Any], models: Optional[ModelBundle] = None,
                 detector: Optional[Detector] = None, load_custom: bool = True):
        self.cfg = cfg
        self.models = models or ModelBundle(cfg, load_custom=load_custom)
        self.detector = detector or Detector(cfg, self.models)
        self.settings: FrameSettings = settings_from_config(cfg)
        self.logger: Optional[EventLogger] = None
        self._fps = 0.0
        self._last_t = 0.0

    @property
    def device(self) -> str:
        return f"GPU: {self.models.device}" if self.models.device != "cpu" else "CPU"

    def start_session(self, prefijo: str = "registro") -> str:
        """Crea un CSV nuevo con marca de tiempo para no sobrescribir resultados."""
        if self.logger:
            self.logger.close()
        ruta = f"{self.cfg['paths']['resultados']}/{prefijo}_{stamp()}.csv"
        self.logger = EventLogger(
            ruta,
            cooldown=float(self.cfg.get("logging", {}).get("cooldown", 3.0)),
            enabled=bool(self.cfg.get("logging", {}).get("csv_enabled", True)),
        )
        self.detector.reset()
        return ruta

    def end_session(self) -> None:
        if self.logger:
            self.logger.close()
            self.logger = None

    def process(self, frame: np.ndarray, t: float,
                settings: Optional[FrameSettings] = None) -> Tuple[np.ndarray, AnalysisResult]:
        s = settings or self.settings
        if t > self._last_t:
            inst = 1.0 / (t - self._last_t)
            self._fps = self._fps * 0.85 + inst * 0.15 if self._fps else inst
            self._last_t = t

        res = self.detector.analyze(frame, t, s)
        res.fps = self._fps
        imagen = render(frame, res, s, self._fps, self.device)
        if self.logger:
            self.logger.log(res)
            self.logger.log_eventos(res)
        return imagen, res

    # -------------------------------------------------------------- modo batch
    def run_video(self, source: Any, output: Optional[str] = None,
                  frame_skip: int = 1, max_seconds: Optional[float] = None) -> str:
        """Procesa un archivo/RTSP sin interfaz y guarda vídeo + CSV."""
        cap = open_source(source, self.cfg)
        fps = source_fps(cap)
        if output is None:
            output = f"{self.cfg['paths']['resultados']}/video_{stamp()}.mp4"
        csv_path = self.start_session("registro_video")
        recorder = VideoRecorder(output, fps)
        ultimo_frame: Optional[np.ndarray] = None
        inicio = time.time()
        n = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                n += 1
                t = n / fps
                if max_seconds and t > max_seconds:
                    break
                if n % frame_skip == 0 or ultimo_frame is None:
                    ultimo_frame, _ = self.process(frame, t)
                recorder.write(ultimo_frame)
        finally:
            cap.release()
            recorder.release()
            self.end_session()
            print(f"Procesados {n} fotogramas")
            print("Vídeo:", output)
            print("CSV:", csv_path)
        return output
