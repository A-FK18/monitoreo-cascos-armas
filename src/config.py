"""Carga de configuración, rutas y clave API (nunca hardcodeada)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Optional[str | Path] = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path else ROOT / "config.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f) or {}

    for key in ("videos", "resultados", "runs", "datasets"):
        raw = Path(cfg.get("paths", {}).get(key, f"data/{key}"))
        resolved = raw if raw.is_absolute() else ROOT / raw
        cfg.setdefault("paths", {})[key] = str(resolved)
        os.makedirs(resolved, exist_ok=True)
    return cfg


def get_api_key(cfg: Dict[str, Any]) -> Optional[str]:
    """Lee la clave de ROBOFLOW_API_KEY (entorno o archivo .env)."""
    env_name = cfg.get("training", {}).get("api_key_env", "ROBOFLOW_API_KEY")
    key = os.environ.get(env_name)
    if key:
        return key.strip().strip("\"'")

    env_file = ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith(env_name + "="):
                return line.split("=", 1)[1].strip().strip("\"'")
    return None


def resolve_model_path(cfg: Dict[str, Any], kind: str) -> str:
    """Resuelve la ruta del peso de un modelo ('casco', 'armas', 'coco', 'pose')."""
    value = cfg.get("models", {}).get(kind, "auto")
    if not value or str(value).lower() == "auto":
        epochs = cfg.get("models", {}).get("epochs", 40)
        return str(Path(cfg["paths"]["runs"]) / f"{kind}_e{epochs}" / "weights" / "best.pt")
    path = Path(str(value))
    return str(path if path.is_absolute() else ROOT / path)


def settings_from_config(cfg: Dict[str, Any]):
    """Crea los ajustes iniciales del panel a partir de config.yaml."""
    from .types import FrameSettings

    det, ui = cfg.get("detection", {}), cfg.get("ui", {})
    return FrameSettings(
        conf_coco=float(det.get("conf_coco", 0.35)),
        conf_pose=float(det.get("conf_pose", det.get("conf_coco", 0.35))),
        conf_casco=float(det.get("conf_casco", 0.25)),
        conf_armas=float(det.get("conf_armas", 0.40)),
        detect_helmets=True,
        detect_weapons=True,
        detect_aggression=bool(cfg.get("aggression", {}).get("enabled", True)),
        show_skeleton=bool(ui.get("show_skeleton", True)),
        show_helmets=bool(ui.get("show_helmets", True)),
        show_weapons=bool(ui.get("show_weapons", True)),
        show_motos=bool(ui.get("show_motos", True)),
        show_aggression=bool(ui.get("show_aggression", True)),
        show_hud=bool(ui.get("show_hud", True)),
    )
