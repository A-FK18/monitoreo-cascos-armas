"""Dibujo de todas las capas sobre el frame (OpenCV puro)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

from .types import AnalysisResult, FrameSettings

# Esqueleto COCO de 17 puntos
LIMBIOS: List[Tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),          # cabeza
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # brazos
    (5, 11), (6, 12), (11, 12),               # torso
    (11, 13), (13, 15), (12, 14), (14, 16),   # piernas
]
COLORES: Dict[int, Tuple[int, int, int]] = {
    0: (255, 200, 0), 1: (255, 200, 0), 2: (255, 200, 0), 3: (255, 200, 0),
    5: (0, 255, 255), 6: (0, 200, 255), 7: (0, 255, 255), 8: (0, 200, 255),
    9: (0, 255, 255), 10: (0, 200, 255),
    11: (0, 255, 0), 12: (0, 255, 0),
    13: (255, 255, 0), 14: (255, 255, 0), 15: (255, 255, 0), 16: (255, 255, 0),
}


def _texto(frame, texto: str, x: int, y: int, color, escala=0.55, grosor=2) -> None:
    cv2.putText(frame, texto, (x, max(y, 16)), cv2.FONT_HERSHEY_SIMPLEX,
                escala, color, grosor, cv2.LINE_AA)


def dibujar_esqueleto(frame: np.ndarray, kp: np.ndarray, conf: float = 0.35) -> None:
    if kp is None or len(kp) < 17:
        return
    for a, b in LIMBIOS:
        if kp[a, 2] >= conf and kp[b, 2] >= conf:
            p1 = (int(kp[a, 0]), int(kp[a, 1]))
            p2 = (int(kp[b, 0]), int(kp[b, 1]))
            cv2.line(frame, p1, p2, COLORES.get(b, (0, 255, 255)), 2, cv2.LINE_AA)
    for i, (x, y, c) in enumerate(kp):
        if c >= conf:
            cv2.circle(frame, (int(x), int(y)), 3, COLORES.get(i, (0, 0, 255)), -1)


def render(frame: np.ndarray, res: AnalysisResult, settings: FrameSettings,
           fps: float = 0.0, device: str = "") -> np.ndarray:
    """Devuelve una copia del frame con todas las capas activas."""
    out = frame.copy()

    if settings.show_skeleton:
        for p in res.persons:
            if p.keypoints is not None:
                dibujar_esqueleto(out, p.keypoints)

    if settings.show_motos:
        for m in res.motos:
            x1, y1, x2, y2 = map(int, m.box)
            color = (0, 0, 255) if m.infraccion else (0, 255, 0)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            _texto(out, f"MOTO Pas:{m.pasajeros} C:{m.con_casco} S:{m.sin_casco}",
                   x1, y1 - 8, color)

    # Personas: caja + ID + estado de casco
    for p in res.persons:
        x1, y1, x2, y2 = map(int, p.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 160, 0), 1)
        if p.helmet == "si":
            estado, color = "CASCO", (0, 200, 0)
        elif p.helmet == "no":
            estado, color = "SIN CASCO", (0, 0, 255)
        else:
            estado, color = "ID?", (200, 200, 200)
        _texto(out, f"ID{p.track_id} {estado}", x1, y2 - 6, color, 0.45, 1)

    if settings.show_helmets:
        for d in res.cascos:
            x1, y1, x2, y2 = map(int, d.box)
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 200, 0), 2)
            _texto(out, "CASCO", x1, y1 - 5, (0, 200, 0), 0.5)
        for d in res.sin_cascos:
            x1, y1, x2, y2 = map(int, d.box)
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
            _texto(out, "SIN CASCO", x1, y1 - 5, (0, 0, 255), 0.5)

    if settings.show_weapons:
        for a in res.weapons:
            x1, y1, x2, y2 = map(int, a.box)
            color = (0, 0, 255) if a.tipo == "fuego" else (0, 140, 255)
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
            _texto(out, f"ARMA {a.tipo.upper()}: {a.name[:14]}", x1, y1 - 8, color, 0.55)

    if settings.show_aggression:
        for e in res.aggression:
            x1, y1, x2, y2 = map(int, e.box)
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.line(out, (x1, y1), (x2, y2), (0, 0, 255), 1)
            cv2.line(out, (x2, y1), (x1, y2), (0, 0, 255), 1)
            _texto(out, f"ALERTA {e.kind} {e.conf:.2f}", x1, y1 - 10, (0, 0, 255), 0.7, 2)

    if settings.show_hud:
        c = res.counts
        texto = (f"Personas:{c.get('personas', 0)}  Motos:{c.get('motos', 0)}  "
                 f"Pasajeros:{c.get('pasajeros', 0)}  Con casco:{c.get('cascos', 0)}  "
                 f"Sin casco:{c.get('sin_casco', 0)}  Armas B:{c.get('armas_blancas', 0)} "
                 f"F:{c.get('armas_fuego', 0)}  Gestos:{c.get('gestos', 0)}  "
                 f"FPS:{fps:.1f}")
        cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
        color = (0, 0, 255) if res.infraccion else (255, 255, 255)
        _texto(out, texto, 8, 19, color, 0.45, 1)
        if device:
            _texto(out, device, 8, out.shape[0] - 8, (200, 200, 200), 0.4, 1)
    return out
