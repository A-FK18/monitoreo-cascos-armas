"""Operaciones geométricas y de clasificación de clases, sin dependencias de YOLO."""

from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np

from .types import Detection, Person


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over Union de dos cajas xyxy."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def contains(outer: Sequence[float], inner: Sequence[float], margin: float = 0.0) -> bool:
    """¿Está `inner` dentro de `outer` (con margen opcional)?"""
    return (outer[0] - margin <= inner[0] and outer[1] - margin <= inner[1]
            and inner[2] <= outer[2] + margin and inner[3] <= outer[3] + margin)


def center_inside(box: Sequence[float], zone: Sequence[float]) -> bool:
    """¿Está el centro de `box` dentro de `zone`?"""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3]


def nms(dets: List[Detection], threshold: float = 0.45) -> List[Detection]:
    """Supresión no máxima para eliminar cajas duplicadas."""
    if not dets:
        return []
    orden = sorted(dets, key=lambda d: d.conf, reverse=True)
    elegidas: List[Detection] = []
    while orden:
        actual = orden.pop(0)
        elegidas.append(actual)
        orden = [d for d in orden if iou(actual.box, d.box) < threshold]
    return elegidas


def match_class(name: str, aliases: Iterable[str]) -> bool:
    """Coincidencia flexible: exacta o por palabras sueltas."""
    nombre = name.lower().strip().replace("_", " ").replace("-", " ")
    for alias in aliases:
        a = alias.lower().strip().replace("_", " ").replace("-", " ")
        if a and (a == nombre or a in nombre):
            return True
    return False


def helmet_status(name: str, with_aliases: Iterable[str], without_aliases: Iterable[str]) -> str:
    """Devuelve 'si', 'no' o 'otro' según el nombre de clase del modelo de cascos."""
    if match_class(name, without_aliases):
        return "no"
    if match_class(name, with_aliases):
        return "si"
    return "otro"


def weapon_type(name: str, melee: Iterable[str], firearm: Iterable[str]) -> str:
    if match_class(name, firearm):
        return "fuego"
    if match_class(name, melee):
        return "blanca"
    return "otra"


def head_roi(person: Person, scale: float = 1.7, min_conf: float = 0.35) -> List[float]:
    """Zona de cabeza: usa los puntos 0-4 del esqueleto o, si falta, el 32% superior de la caja."""
    if person.keypoints is not None and len(person.keypoints) >= 5:
        puntos = person.keypoints[0:5]
        validos = puntos[puntos[:, 2] >= min_conf]
        if len(validos):
            x1, y1 = validos[:, :2].min(axis=0)
            x2, y2 = validos[:, :2].max(axis=0)
            ancho = max(float(x2 - x1), person.height * 0.13)
            alto = max(float(y2 - y1), ancho)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            ancho, alto = ancho * scale, alto * scale
            return [cx - ancho / 2, cy - alto / 2, cx + ancho / 2, cy + alto / 2]

    x1, y1, x2, _ = map(float, person.box)
    alto = (float(person.box[3]) - y1) * 0.32
    return [x1, y1, x2, y1 + alto]


def upper_body_points(keypoints: np.ndarray, conf: float = 0.35) -> np.ndarray:
    """Hombros, codos, muñecas y cabeza (índices 0, 5, 6, 7, 8, 9, 10)."""
    idx = [0, 5, 6, 7, 8, 9, 10]
    pts = keypoints[idx]
    return pts[pts[:, 2] >= conf][:, :2]


def dist_norm(a: np.ndarray, b: np.ndarray, body_height: float) -> float:
    """Distancia euclídea normalizada por una altura corporal."""
    return float(np.linalg.norm(a - b)) / max(float(body_height), 1.0)
