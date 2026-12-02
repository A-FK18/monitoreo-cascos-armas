"""Carga y ejecución de los modelos YOLO (con importación diferida de ultralytics)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import resolve_model_path
from .types import Detection

try:  # solo se usa para decidir el dispositivo; no es obligatorio en tests
    import torch

    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    _HAS_TORCH = False


class ModelBundle:
    """Carga los 4 modelos del notebook y expone una interfaz uniforme.

    Si falta un peso entrenado (casco/armas), el modelo se marca como no
    disponible y el sistema sigue funcionando con pose + COCO. Así puedes abrir
    el proyecto en VS Code antes de entrenar o copiar los .pt desde Drive.
    """

    def __init__(self, cfg: Dict[str, Any], load_custom: bool = True):
        self.cfg = cfg
        self.device = self._resolve_device(cfg.get("models", {}).get("device", "auto"))
        self.models: Dict[str, Any] = {}
        self.available: Dict[str, bool] = {}
        self.paths: Dict[str, str] = {}

        for kind in ("coco", "pose"):
            path = resolve_model_path(cfg, kind)
            self.paths[kind] = path
            self.models[kind] = self._load(path, required=True, kind=kind)

        if load_custom:
            for kind in ("casco", "armas"):
                path = resolve_model_path(cfg, kind)
                self.paths[kind] = path
                self.models[kind] = self._load(path, required=False, kind=kind)
        else:
            for kind in ("casco", "armas"):
                self.paths[kind] = resolve_model_path(cfg, kind)
                self.models[kind] = None
                self.available[kind] = False

    # ------------------------------------------------------------------ carga
    @staticmethod
    def _resolve_device(prefer: str) -> Optional[str]:
        if prefer and prefer.lower() != "auto":
            return prefer
        if _HAS_TORCH and torch.cuda.is_available():
            return "cuda"
        return "cpu"

    def _load(self, path: str, required: bool, kind: str):
        from ultralytics import YOLO  # importación diferida

        if not Path(path).exists() and kind not in ("coco", "pose"):
            print(f"[{kind}] No encuentro {path}")
            print(f"       Entrena con: python tools/train.py --model {kind}")
            print("       O copia el best.pt de Drive a esa ruta. Se desactiva este modelo.")
            self.available[kind] = False
            return None

        print(f"[{kind}] Cargando {path} (device={self.device})")
        model = YOLO(path)
        self.available[kind] = True
        return model

    # ------------------------------------------------------------- predicción
    def _predict(self, kind: str, frame: np.ndarray, conf: float,
                 classes: Optional[List[int]] = None) -> List[Detection]:
        model = self.models.get(kind)
        if model is None:
            return []
        kwargs: Dict[str, Any] = {"conf": conf, "verbose": False}
        if self.device:
            kwargs["device"] = self.device
        if classes is not None:
            kwargs["classes"] = classes
        result = model.predict(frame, **kwargs)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        nombres = getattr(model, "names", {})
        dets: List[Detection] = []
        for b in boxes:
            cls = int(b.cls.item())
            dets.append(Detection(
                box=b.xyxy[0].detach().cpu().numpy().astype(float),
                conf=float(b.conf.item()),
                cls=cls,
                name=str(nombres.get(cls, cls)),
            ))
        return dets

    def predict_motos(self, frame: np.ndarray, conf: float, class_id: int) -> List[Detection]:
        return self._predict("coco", frame, conf, classes=[class_id])

    def predict_pose(self, frame: np.ndarray, conf: float) -> Tuple[List[Detection], np.ndarray]:
        """Devuelve (personas, keypoints). Si YOLO no da caja, la deduce del esqueleto."""
        model = self.models.get("pose")
        if model is None:
            return [], np.empty((0, 17, 3), dtype=float)

        kwargs: Dict[str, Any] = {"conf": conf, "verbose": False}
        if self.device:
            kwargs["device"] = self.device
        result = model.predict(frame, **kwargs)[0]

        personas: List[Detection] = []
        boxes = result.boxes
        if boxes is not None:
            nombres = getattr(model, "names", {})
            for b in boxes:
                cls = int(b.cls.item())
                personas.append(Detection(
                    box=b.xyxy[0].detach().cpu().numpy().astype(float),
                    conf=float(b.conf.item()),
                    cls=cls,
                    name=str(nombres.get(cls, cls)),
                ))

        kps = np.empty((0, 17, 3), dtype=float)
        if getattr(result, "keypoints", None) is not None:
            kps = result.keypoints.data.detach().cpu().numpy().astype(float)

        # Mejora del mapeo corporal: si hay esqueleto pero no caja, construimos la caja.
        if len(kps) and len(personas) < len(kps):
            for i in range(len(personas), len(kps)):
                validos = kps[i][kps[i][:, 2] >= 0.2][:, :2]
                if len(validos) < 3:
                    continue
                x1, y1 = validos.min(axis=0)
                x2, y2 = validos.max(axis=0)
                pad = max(x2 - x1, y2 - y1) * 0.08
                box = np.array([x1 - pad, y1 - pad, x2 + pad, y2 + pad], dtype=float)
                personas.append(Detection(box, conf, 0, "person"))
        return personas, kps

    def predict_casco(self, frame: np.ndarray, conf: float) -> List[Detection]:
        return self._predict("casco", frame, conf)

    def predict_armas(self, frame: np.ndarray, conf: float) -> List[Detection]:
        return self._predict("armas", frame, conf)
