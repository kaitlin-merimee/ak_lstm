"""Central path loader — resolves ${...} references in config/paths.yml.
Every notebook imports `load_paths()` so no path is ever hardcoded."""
import re
from pathlib import Path
import yaml

def load_paths(config_path="config/paths.yml"):
    with open(config_path) as f:
        raw = yaml.safe_load(f)

    flat = {}
    def _flatten(d, prefix=""):
        for k, v in d.items():
            key = f"{prefix}{k}"
            if isinstance(v, dict):
                _flatten(v, prefix=f"{key}.")
            else:
                flat[key] = v
    _flatten(raw)

    top = {k: v for k, v in raw.items() if isinstance(v, str)}
    def _resolve(val):
        if not isinstance(val, str):
            return val
        for _ in range(5):
            m = re.findall(r"\$\{(\w+)\}", val)
            if not m:
                break
            for ref in m:
                val = val.replace(f"${{{ref}}}", str(top.get(ref, raw.get(ref, ""))))
        return val

    return {k: _resolve(v) for k, v in flat.items()}
