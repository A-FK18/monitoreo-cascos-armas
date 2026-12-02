"""Registro CSV de conteos y eventos, con cooldown y acceso seguro desde la UI."""

from __future__ import annotations

import csv
import threading
from pathlib import Path
from typing import Any, Dict, List

from .types import AnalysisResult

HEADER = [
    "Tiempo_seg", "Personas", "Motos", "Pasajeros_en_motos", "Con_Casco",
    "Sin_Casco", "Armas_blancas", "Armas_fuego", "Gestos", "Infraccion", "Detalle",
]


class EventLogger:
    def __init__(self, ruta: str, cooldown: float = 3.0, enabled: bool = True):
        self.ruta = Path(ruta)
        self.cooldown = float(cooldown)
        self.enabled = bool(enabled)
        self._ultimo = -cooldown
        self._lock = threading.Lock()
        self._eventos: List[Dict[str, Any]] = []
        self._archivo = None
        self._writer = None
        if self.enabled:
            self.ruta.parent.mkdir(parents=True, exist_ok=True)
            self._archivo = open(self.ruta, "w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._archivo)
            self._writer.writerow(HEADER)

    def log(self, res: AnalysisResult) -> None:
        """Escribe una fila de conteos si hay detecciones y pasó el cooldown."""
        c = res.counts
        hay = any(c.get(k, 0) > 0 for k in
                  ("personas", "motos", "cascos", "sin_casco", "armas_blancas", "armas_fuego"))
        if not hay or res.t - self._ultimo < self.cooldown:
            return
        self._ultimo = res.t
        fila = [
            round(res.t, 1), c.get("personas", 0), c.get("motos", 0), c.get("pasajeros", 0),
            c.get("cascos", 0), c.get("sin_casco", 0), c.get("armas_blancas", 0),
            c.get("armas_fuego", 0), c.get("gestos", 0),
            "SI" if res.infraccion else "NO",
            ";".join(e.kind for e in res.aggression),
        ]
        if self._writer:
            with self._lock:
                self._writer.writerow(fila)
                self._archivo.flush()

    def log_eventos(self, res: AnalysisResult) -> None:
        """Guarda cada aviso de golpe/pelea y lo expone a la interfaz."""
        for e in res.aggression:
            entrada = {
                "tiempo": round(e.t, 1), "tipo": e.kind,
                "personas": ",".join(str(i) for i in e.person_ids),
                "conf": round(e.conf, 2), "detalle": e.detail,
            }
            with self._lock:
                self._eventos.append(entrada)
                if len(self._eventos) > 300:
                    self._eventos.pop(0)
                if self._writer:
                    self._writer.writerow([
                        round(e.t, 1), "", "", "", "", "", "", "", 1, "SI",
                        f"{e.kind} IDs={entrada['personas']} conf={entrada['conf']}",
                    ])
                    self._archivo.flush()

    def eventos(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._eventos)

    def close(self) -> None:
        if self._archivo:
            with self._lock:
                self._archivo.close()
            self._archivo = None
            self._writer = None
