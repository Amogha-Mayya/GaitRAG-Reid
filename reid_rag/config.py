import copy
import os

import yaml

DEFAULT = os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")


def _merge(a, b):
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            _merge(a[k], v)
        else:
            a[k] = v
    return a


def load_config(path=None, overrides=None):
    cfg = yaml.safe_load(open(DEFAULT))
    if path and os.path.abspath(path) != os.path.abspath(DEFAULT):
        _merge(cfg, yaml.safe_load(open(path)))
    for item in overrides or []:          # e.g. retrieval.top_k=20
        key, val = item.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return copy.deepcopy(cfg)
