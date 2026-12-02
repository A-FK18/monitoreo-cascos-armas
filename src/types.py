"""Estructuras de datos compartidas por todo el pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Detection:
    """Una detección cruda de YOLO en coordenadas de imagen (x1, y1, x2, y2)."""

    box: np.ndarray
    conf: float
    cls: int
    name: str


@dataclass
class Person:
    """Persona detectada por el modelo de pose, con su esqueleto de 17 puntos."""

    track_id: int
    box: np.ndarray
    keypoints: Optional[np.ndarray] = None
    conf: float = 0.0
    helmet: str = "desconocido"          # si | no | desconocido
    helmet_conf: float = 0.0
    weapons: List[str] = field(default_factory=list)

    @property
    def height(self) -> float:
        return max(float(self.box[3] - self.box[1]), 1.0)


@dataclass
class MotoInfo:
    box: np.ndarray
    pasajeros: int = 0
    con_casco: int = 0
    sin_casco: int = 0
    infraccion: bool = False


@dataclass
class WeaponInfo:
    box: np.ndarray
    name: str
    tipo: str                            # blanca | fuego | otra
    conf: float
    person_id: Optional[int] = None


@dataclass
class AggressionEvent:
    """Golpe, patada o pelea detectada a partir del esqueleto."""

    kind: str                            # GOLPE | PATADA | PELEA
    person_ids: Tuple[int, ...]
    conf: float
    t: float
    box: np.ndarray                      # zona a resaltar en la imagen
    detail: str = ""


@dataclass
class FrameSettings:
    """Ajustes que el panel de control puede cambiar en caliente."""

    conf_coco: float = 0.35
    conf_pose: float = 0.35
    conf_casco: float = 0.25
    conf_armas: float = 0.40
    detect_helmets: bool = True
    detect_weapons: bool = True
    detect_aggression: bool = True
    show_skeleton: bool = True
    show_helmets: bool = True
    show_weapons: bool = True
    show_motos: bool = True
    show_aggression: bool = True
    show_hud: bool = True


@dataclass
class AnalysisResult:
    t: float
    persons: List[Person] = field(default_factory=list)
    motos: List[MotoInfo] = field(default_factory=list)
    weapons: List[WeaponInfo] = field(default_factory=list)
    aggression: List[AggressionEvent] = field(default_factory=list)
    cascos: List[Detection] = field(default_factory=list)
    sin_cascos: List[Detection] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)
    infraccion: bool = False
    fps: float = 0.0
