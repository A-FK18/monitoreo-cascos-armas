"""Detección de gestos agresivos (golpes, patadas y peleas) a partir del esqueleto.

No necesita un modelo adicional: reutiliza los 17 keypoints de YOLO-pose.
Para cada persona se guarda un histórico de keypoints relativo a los hombros, de
modo que el movimiento del cuerpo o de la cámara no se confunda con un golpe.
"""

from __future__ import annotations

from collections import defaultdict, deque
from itertools import combinations
from typing import Any, Deque, Dict, List, Tuple

import numpy as np

from .geometry import upper_body_points
from .tracking import SimpleTracker
from .types import AggressionEvent, Person

WRISTS = (9, 10)
ANKLES = (15, 16)
SHOULDERS = (5, 6)


def normalize_keypoints(person: Person) -> np.ndarray:
    """Keypoints (x, y, conf) relativos al centro de hombros y a la altura corporal."""
    kp = person.keypoints
    if kp is None or len(kp) < 17:
        return np.empty((0, 3), dtype=float)
    hombros = kp[list(SHOULDERS)]
    validos = hombros[hombros[:, 2] >= 0.30]
    if len(validos):
        origen = validos[:, :2].mean(axis=0)
    else:
        origen = np.array([(person.box[0] + person.box[2]) / 2,
                           (person.box[1] + person.box[3]) / 2])
    xy = (kp[:, :2] - origen) / max(person.height, 1.0)
    return np.column_stack([xy, kp[:, 2]])


def keypoint_speed(actual: np.ndarray, anterior: np.ndarray, dt: float,
                   indices: Tuple[int, ...], min_conf: float = 0.35) -> float:
    """Velocidad máxima (en alturas corporales/segundo) de un grupo de puntos."""
    if dt <= 1e-3 or actual.shape[0] <= max(indices) or anterior.shape[0] <= max(indices):
        return 0.0
    velocidades = []
    for i in indices:
        if actual[i, 2] >= min_conf and anterior[i, 2] >= min_conf:
            velocidades.append(float(np.linalg.norm(actual[i, :2] - anterior[i, :2])) / dt)
    return max(velocidades, default=0.0)


def proximity(a: Person, b: Person, min_conf: float = 0.35) -> float:
    """Distancia mínima entre partes altas del cuerpo, normalizada por altura."""
    if a.keypoints is None or b.keypoints is None:
        return float("inf")
    pa, pb = upper_body_points(a.keypoints, min_conf), upper_body_points(b.keypoints, min_conf)
    if not len(pa) or not len(pb):
        return float("inf")
    altura = (a.height + b.height) / 2
    return min(float(np.linalg.norm(p - q)) / altura for p in pa for q in pb)


def arm_raised(person: Person, threshold: float = 0.12) -> bool:
    """¿Tiene alguna muñeca claramente por encima del hombro?"""
    kp = person.keypoints
    if kp is None or len(kp) <= max(WRISTS):
        return False
    for w, s in zip(WRISTS, SHOULDERS):
        if kp[w, 2] >= 0.35 and kp[s, 2] >= 0.35:
            if kp[w, 1] < kp[s, 1] - threshold * person.height:
                return True
    return False


class AggressionDetector:
    """Detecta peleas/golpes y mantiene el histórico necesario para medir velocidad."""

    def __init__(self, cfg: Dict[str, Any]):
        c = cfg.get("aggression", {})
        self.min_person_conf = float(c.get("min_person_conf", 0.35))
        self.history_seconds = float(c.get("history_seconds", 2.0))
        self.max_persons = int(c.get("max_persons", 20))
        self.punch_speed = float(c.get("punch_speed", 1.6))
        self.kick_speed = float(c.get("kick_speed", 1.4))
        self.proximity_limit = float(c.get("proximity", 0.60))
        self.raised_arm = float(c.get("raised_arm", 0.12))
        self.min_hits = int(c.get("min_hits", 2))
        self.window = float(c.get("window_seconds", 1.5))
        self.min_confidence = float(c.get("min_confidence", 0.55))
        self.cooldown = float(c.get("cooldown", 4.0))

        self.tracker = SimpleTracker(
            match_distance=float(c.get("match_distance", 0.45)),
            max_missed=max(2, int(float(c.get("max_age", 0.6)) * 20)),
        )
        self.history: Dict[int, Deque[Tuple[float, np.ndarray]]] = defaultdict(deque)
        self.hits: Dict[Tuple[int, int], Deque[float]] = defaultdict(deque)
        self.last_event: Dict[Tuple[Tuple[int, int], str], float] = {}

    def reset(self) -> None:
        self.tracker.reset()
        self.history.clear()
        self.hits.clear()
        self.last_event.clear()

    def update(self, persons: List[Person], t: float) -> List[AggressionEvent]:
        # 1) Identidades estables
        tracked = self.tracker.update([p.box for p in persons])
        for i, (tid, _) in enumerate(tracked):
            if i < len(persons):
                persons[i].track_id = tid

        # 2) Histórico de esqueletos
        activos = [p for p in persons
                   if p.keypoints is not None and p.conf >= self.min_person_conf]
        for p in activos[: self.max_persons]:
            q = self.history[p.track_id]
            q.append((t, normalize_keypoints(p)))
            while q and t - q[0][0] > self.history_seconds:
                q.popleft()
        ids_activos = {p.track_id for p in activos}
        for tid in list(self.history):
            if tid not in ids_activos and t - self.history[tid][-1][0] > self.history_seconds:
                del self.history[tid]

        eventos: List[AggressionEvent] = []
        for a, b in combinations(activos, 2):
            eventos.extend(self._analizar_pareja(a, b, t))
        return eventos

    # ---------------------------------------------------------------- internos
    def _velocidad(self, tid: int, t: float) -> Tuple[float, float]:
        """Devuelve (velocidad_muñecas, velocidad_tobillos)."""
        q = self.history.get(tid)
        if not q or len(q) < 2:
            return 0.0, 0.0
        # Comparar con la muestra útil MÁS RECIENTE (no con la más antigua):
        # así un segundo golpe seguido también se mide aunque el muestreo sea lento.
        anterior_t, anterior = None, None
        for tq, kp in reversed(q):
            if t - tq >= 0.08:  # evita dividir por un dt casi cero
                anterior_t, anterior = tq, kp
                break
        if anterior is None:
            return 0.0, 0.0
        actual = q[-1][1]
        if actual.shape[0] == 0 or anterior.shape[0] == 0:
            return 0.0, 0.0
        puño = keypoint_speed(actual, anterior, t - anterior_t, WRISTS)
        patada = keypoint_speed(actual, anterior, t - anterior_t, ANKLES)
        return puño, patada

    def _analizar_pareja(self, a: Person, b: Person, t: float) -> List[AggressionEvent]:
        dist = proximity(a, b, self.min_person_conf)
        if dist > self.proximity_limit:
            return []

        puño_a, patada_a = self._velocidad(a.track_id, t)
        puño_b, patada_b = self._velocidad(b.track_id, t)
        mejores = [
            (puño_a, a, "GOLPE"),
            (puño_b, b, "GOLPE"),
            (patada_a, a, "PATADA"),
            (patada_b, b, "PATADA"),
        ]
        velocidad, agresor, tipo = max(mejores, key=lambda x: x[0])
        umbral = self.punch_speed if tipo == "GOLPE" else self.kick_speed
        if velocidad < umbral:
            return []

        cercania = 1.0 - min(dist / self.proximity_limit, 1.0)
        postura = 1.0 if arm_raised(agresor, self.raised_arm) else 0.0
        score = min(1.0, 0.65 * min(velocidad / umbral, 1.5) / 1.5
                    + 0.25 * cercania + 0.10 * postura)
        if score < self.min_confidence:
            return []

        pareja = tuple(sorted((a.track_id, b.track_id)))
        historial = self.hits[pareja]
        historial.append(t)
        while historial and t - historial[0] > self.window:
            historial.popleft()

        zona = np.array([
            min(a.box[0], b.box[0]), min(a.box[1], b.box[1]),
            max(a.box[2], b.box[2]), max(a.box[3], b.box[3]),
        ])
        detalle = f"vel={velocidad:.2f} dist={dist:.2f} postura={postura:.0f}"

        eventos: List[AggressionEvent] = []
        if len(historial) >= self.min_hits:
            if self._permitir(pareja, "PELEA", t):
                eventos.append(AggressionEvent(
                    "PELEA", pareja, score, t, zona,
                    f"{len(historial)} impactos en {self.window:.1f}s",
                ))
                historial.clear()
        elif self._permitir(pareja, tipo, t):
            eventos.append(AggressionEvent(tipo, pareja, score, t, zona, detalle))
        return eventos

    def _permitir(self, pareja: Tuple[int, int], tipo: str, t: float) -> bool:
        clave = (pareja, tipo)
        ultimo = self.last_event.get(clave, -1e9)
        if t - ultimo < self.cooldown:
            return False
        self.last_event[clave] = t
        return True
