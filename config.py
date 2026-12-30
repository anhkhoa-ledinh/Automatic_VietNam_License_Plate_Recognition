import json
from pathlib import Path

PATH = Path(__file__).resolve().parent / "config.json"
DEFAULT = {
    "video": "video_01.mp4",
    "start": 0,
    "every": 1,
    "conf": 0.3,
    "zones": [],          
}

def load():
    cfg = dict(DEFAULT)
    if PATH.exists():
        try:
            cfg.update(json.loads(PATH.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, ValueError):
            raise SystemExit(f"{PATH.name} sai định dạng, hãy sửa hoặc xóa file này")
    return cfg


def save(cfg):
    PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")