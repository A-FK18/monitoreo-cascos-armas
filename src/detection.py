"""Lógica de detección: personas, motos, cascos, armas e infracciones.

Mejoras frente al notebook original:
  * el casco se empareja con la ZONA DE CABEZA del esqueleto, no solo con la moto;
  * las armas se emparejan con la persona (caja o muñecas) y se separan en
    'blanca' / 'fuego';
  * se eliminan duplicados con NMS y se dan IDs estables con un tracker simple;
  * se mantiene el conteo unos segundos para evitar parpadeos.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from .aggression import AggressionDetector
from .config import settings_from_config  # noqa: F401 (reexport útil)
from .geometry import (center_inside, contains, head_roi, helmet_status, iou,
                       nms, weapon_type)
from .tracking import SimpleTracker
from .types import (AnalysisResult, Detection, FrameSettings, MotoInfo,
                    Person, WeaponInfo)


class Detector:
    def __init__(self, cfg: Dict[str, Any], models):
        self.cfg = cfg
        self.models = models
        d = cfg.get("detection", {})
        self.nms_iou = float(d.get("nms_iou", 0.45))
        self.moto_class = int(d.get("moto_class_id", 3))
        self.with_alias = d.get("helmet_with", ["helmet", "casco"])
        self.without_alias = d.get("helmet_without", ["no helmet", "sin casco"])
        self.melee_alias = d.get("weapon_melee", ["knife", "cuchillo"])
        self.firearm_alias = d.get("weapon_firearm", ["gun", "pistola"])
        self.ignore_alias = d.get("weapon_ignore", ["0", "person"])
        self.require_person_helmet = bool(d.get("helmet_require_person", True))
        self.require_person_weapon = bool(d.get("weapon_require_person", True))
        self.head_scale = float(d.get("head_roi_scale", 1.7))
        self.head_conf = float(d.get("min_head_conf", 0.35))
        self.min_match_iou = float(d.get("min_match_iou", 0.12))
        self.hand_dist = float(d.get("hand_match_dist", 0.45))

        self.person_tracker = SimpleTracker(0.40, 8)
        self.moto_tracker = SimpleTracker(0.45, 8)
        self.aggression = AggressionDetector(cfg)
        self.hold = float(cfg.get("logging", {}).get("hold", 1.0))
        self._last_counts: Dict[str, Tuple[int, float]] = {}
        self._persons_actuales: List[Person] = []

    def reset(self) -> None:
        self.person_tracker.reset()
        self.moto_tracker.reset()
        self.aggression.reset()
        self._last_counts.clear()

    # ------------------------------------------------------------- flujo principal
    def analyze(self, frame: np.ndarray, t: float, settings: FrameSettings) -> AnalysisResult:
        # 1) Motos y esqueleto
        motos_raw = self.models.predict_motos(frame, settings.conf_coco, self.moto_class)
        personas_raw, kps = self.models.predict_pose(frame, settings.conf_pose)

        tracked_p = self.person_tracker.update([d.box for d in personas_raw])
        persons: List[Person] = []
        for i, (tid, caja) in enumerate(tracked_p):
            kp = kps[i] if i < len(kps) else None
            det = personas_raw[i] if i < len(personas_raw) else None
            persons.append(Person(
                track_id=tid, box=caja, keypoints=kp,
                conf=det.conf if det else settings.conf_pose,
            ))
        self._persons_actuales = persons

        tracked_m = self.moto_tracker.update([d.box for d in motos_raw])
        motos: List[MotoInfo] = [MotoInfo(box=caja) for _, caja in tracked_m]

        # 2) Cascos: asociar con la cabeza de cada persona
        cascos, sin_cascos = [], []
        if settings.detect_helmets and self.models.available.get("casco", False):
            crudos = nms(self.models.predict_casco(frame, settings.conf_casco), self.nms_iou)
            for det in crudos:
                estado = helmet_status(det.name, self.with_alias, self.without_alias)
                if estado == "otro":
                    continue
                (cascos if estado == "si" else sin_cascos).append(det)
                if not self.require_person_helmet:
                    continue
                mejor, mejor_iou = None, self.min_match_iou
                for p in persons:
                    zona = head_roi(p, self.head_scale, self.head_conf)
                    valor = iou(det.box, zona)
                    if valor > mejor_iou or (valor > 0 and contains(zona, det.box, 0.15)):
                        mejor, mejor_iou = p, max(valor, mejor_iou)
                if mejor is not None:
                    if estado == "si" and det.conf >= mejor.helmet_conf:
                        mejor.helmet, mejor.helmet_conf = "si", det.conf
                    elif estado == "no" and mejor.helmet != "si":
                        mejor.helmet, mejor.helmet_conf = "no", det.conf

        # 3) Armas: clasificar y asociar con la persona más cercana
        armas: List[WeaponInfo] = []
        if settings.detect_weapons and self.models.available.get("armas", False):
            crudos = nms(self.models.predict_armas(frame, settings.conf_armas), self.nms_iou)
            for det in crudos:
                if any(alias.lower() in det.name.lower() for alias in self.ignore_alias):
                    continue
                tipo = weapon_type(det.name, self.melee_alias, self.firearm_alias)
                if tipo == "otra":
                    continue
                persona, _ = self._persona_para(det)
                if self.require_person_weapon and persona is None:
                    continue
                arma = WeaponInfo(det.box, det.name, tipo, det.conf,
                                  persona.track_id if persona else None)
                armas.append(arma)
                if persona is not None:
                    persona.weapons.append(f"{tipo}:{det.name}")

        # 4) Motos: conteo por zona
        for m in motos:
            x1, y1, x2, y2 = m.box
            zona = (x1, y1 - (y2 - y1), x2, y2)
            dentro = [p for p in persons if center_inside(p.box, zona)]
            m.pasajeros = len(dentro)
            m.con_casco = sum(p.helmet == "si" for p in dentro)
            m.sin_casco = sum(p.helmet == "no" for p in dentro)
            m.infraccion = m.pasajeros > 2 or m.sin_casco > 0 or bool(armas)

        # 5) Gestos agresivos
        eventos = self.aggression.update(persons, t) if settings.detect_aggression else []

        # 6) Conteos estabilizados
        counts = {
            "personas": len(persons),
            "motos": len(motos),
            "cascos": len(cascos),
            "sin_casco": len(sin_cascos),
            "armas_blancas": sum(a.tipo == "blanca" for a in armas),
            "armas_fuego": sum(a.tipo == "fuego" for a in armas),
            "pasajeros": sum(m.pasajeros for m in motos),
            "gestos": len(eventos),
        }
        for clave, valor in counts.items():
            if valor == 0:
                anterior, momento = self._last_counts.get(clave, (0, -1e9))
                if anterior > 0 and t - momento <= self.hold:
                    counts[clave] = anterior
            if counts[clave] > 0:
                self._last_counts[clave] = (counts[clave], t)

        infraccion = any(m.infraccion for m in motos) or bool(armas) or bool(eventos)
        return AnalysisResult(
            t=t, persons=persons, motos=motos, weapons=armas, aggression=eventos,
            cascos=cascos, sin_cascos=sin_cascos, counts=counts, infraccion=infraccion,
        )

    # ------------------------------------------------------------------- ayuda
    def _persona_para(self, det: Detection):
        """Persona con mayor solapamiento o con la muñeca más cercana al arma."""
        mejor, mejor_score = None, 0.0
        cx, cy = (det.box[0] + det.box[2]) / 2, (det.box[1] + det.box[3]) / 2
        centro = np.array([cx, cy])
        for p in self._persons_actuales:
            valor = iou(det.box, p.box)
            if p.keypoints is not None:
                munecas = p.keypoints[[9, 10]]
                validas = munecas[munecas[:, 2] >= 0.30]
                if len(validas):
                    dist = min(float(np.linalg.norm(centro - w[:2])) for w in validas)
                    valor = max(valor, 1.0 - dist / (p.height * self.hand_dist))
            if valor > mejor_score:
                mejor, mejor_score = p, valor
        return mejor, mejor_score
