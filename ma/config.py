"""config.yaml loading, --set overrides, and path resolution."""
import copy
import os
from pathlib import Path

import yaml

from . import PIPE

DEFAULT = PIPE / "config.yaml"


def _set(d, dotted, value):
    keys = dotted.split(".")
    for k in keys[:-1]:
        if k not in d or not isinstance(d[k], dict):
            raise KeyError(f"--set {dotted}: no section '{k}'")
        d = d[k]
    if keys[-1] not in d and not isinstance(d, dict):
        raise KeyError(f"--set {dotted}: unknown key")
    d[keys[-1]] = value


def _merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load(path=None, overrides=()):
    """path: YAML file (default config.yaml); overrides: ["timing.motion_s=7", ...] (values parsed as YAML)."""
    with open(DEFAULT) as fh:
        cfg = yaml.safe_load(fh)
    if path is not None and Path(path).resolve() != DEFAULT.resolve():
        with open(path) as fh:                       # e.g. an older run's config_used.yaml: keys it lacks
            cfg = _merge(cfg, yaml.safe_load(fh))    # (newer options) come from config.yaml
    for o in overrides or ():
        if "=" not in o:
            raise ValueError(f"--set expects key=value, got {o!r}")
        k, v = o.split("=", 1)
        _set(cfg, k.strip(), yaml.safe_load(v))
    return cfg


def resolve(p):
    """Path from the config: ~ expanded, relative paths are relative to alertness_pipeline/."""
    if p is None:
        return None
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else PIPE / p


def dump(cfg):
    return yaml.safe_dump(copy.deepcopy(cfg), sort_keys=False)
