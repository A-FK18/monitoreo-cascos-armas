"""Seguimiento sencillo por centroide para dar estabilidad a las detecciones.

No necesita ByteTrack ni ReID: empareja cada detección con la pista más cercana
usando distancia normalizada por el tamaño de la caja. Suficiente para conteos y
para asociar los keypoints de un fotograma con los del anterior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np


@dataclass
class Track:
    track_id: int
    box: np.ndarray
    missed: int = 0
    hits: int = 1

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.box[0] + self.box[2]) / 2,
                         (self.box[1] + self.box[3]) / 2], dtype=float)


@dataclass
class SimpleTracker:
    """Mantiene IDs entre cuadros para personas y motos."""

    match_distance: float = 0.45
    max_missed: int = 6
    _tracks: Dict[int, Track] = field(default_factory=dict)
    _next_id: int = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def update(self, boxes: Sequence[Sequence[float]]) -> List[Tuple[int, np.ndarray]]:
        """Devuelve una lista de (track_id, caja) en el mismo orden que `boxes`."""
        detections = [np.asarray(b, dtype=float) for b in boxes]
        used: set[int] = set()
        resultados: List[Tuple[int, np.ndarray]] = []

        for det in detections:
            cdet = np.array([(det[0] + det[2]) / 2, (det[1] + det[3]) / 2])
            altura = max(float(det[3] - det[1]), 1.0)
            mejor_id, mejor_dist = None, self.match_distance
            for tid, track in self._tracks.items():
                if tid in used:
                    continue
                dist = float(np.linalg.norm(cdet - track.center)) / altura
                if dist < mejor_dist:
                    mejor_id, mejor_dist = tid, dist

            if mejor_id is None:
                mejor_id = self._next_id
                self._next_id += 1
                self._tracks[mejor_id] = Track(mejor_id, det.copy())
            else:
                self._tracks[mejor_id].box = det.copy()
                self._tracks[mejor_id].missed = 0
                self._tracks[mejor_id].hits += 1
            used.add(mejor_id)
            resultados.append((mejor_id, det.copy()))

        for tid in list(self._tracks):
            if tid not in used:
                self._tracks[tid].missed += 1
                if self._tracks[tid].missed > self.max_missed:
                    del self._tracks[tid]
        return resultados
