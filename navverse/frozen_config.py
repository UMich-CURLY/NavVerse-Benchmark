"""Store fully constructed simulator settings without rerunning config constructors."""

from __future__ import annotations

import importlib
import os
from enum import Enum
from pathlib import Path

import yaml


def _symbol(value):
    return f"{value.__module__}:{value.__qualname__}"


def _resolve(name):
    module, path = name.split(":", 1)
    value = importlib.import_module(module)
    for part in path.split("."):
        value = getattr(value, part)
    return value


def _encode_object(value):
    if callable(value):
        name = _symbol(value)
        if _resolve(name) is not value:
            raise ValueError(f"Configuration callable is not importable: {name}")
        return {"_symbol_": name}
    if hasattr(value, "__dict__"):
        return {"_type_": _symbol(type(value)),
                "state": {key: encode(item) for key, item in vars(value).items()}}
    raise TypeError(f"Unsupported configuration value: {type(value)}")


def encode(value):
    if isinstance(value, Enum):
        return {"_enum_": [_symbol(type(value)), value.name]}
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, tuple):
        return {"_tuple_": [encode(item) for item in value]}
    if isinstance(value, slice):
        return {"_slice_": [value.start, value.stop, value.step]}
    return _encode_object(value)


def decode(value):
    if isinstance(value, list):
        return [decode(item) for item in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {"_tuple_"}:
        return tuple(decode(item) for item in value["_tuple_"])
    if set(value) == {"_slice_"}:
        return slice(*value["_slice_"])
    if set(value) == {"_symbol_"}:
        return _resolve(value["_symbol_"])
    if set(value) == {"_enum_"}:
        name, member = value["_enum_"]
        return _resolve(name)[member]
    if set(value) == {"_type_", "state"}:
        cls = _resolve(value["_type_"])
        instance = cls.__new__(cls)
        for key, item in value["state"].items():
            setattr(instance, key, decode(item))
        return instance
    return {key: decode(item) for key, item in value.items()}


def save_environment(path, env_cfg):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    data = encode(env_cfg)
    if encode(decode(data)) != data:
        raise ValueError("Frozen environment configuration failed round-trip")
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def load_environment(path):
    path = Path(path)
    data = yaml.safe_load(path.read_text())
    config = decode(data)
    if encode(config) != data:
        raise ValueError(f"Frozen environment configuration failed round-trip: {path}")
    return config


def protocol_environment(args):
    protocol = getattr(args, "episode_protocol", None)
    if not protocol:
        return None
    if args.robot_name != protocol["robot"]:
        raise ValueError("Episode protocol robot does not match the requested robot")
    fixed_args = {
        "simulation_seed": protocol["simulation_seed"],
        "simulation_torch_deterministic": protocol["simulation_torch_deterministic"],
        "reference_stop_mode": protocol["reference_stop_mode"],
        "controlled_episode_timeout_s": protocol["episode_timeout_s"],
        "disable_camera": False,
        "disable_termination": False,
    }
    for key, expected in fixed_args.items():
        if getattr(args, key, None) != expected:
            raise ValueError(f"Frozen episode protocol requires {key}={expected}")
    if os.environ.get("NAVVERSE_LEGACY_VCP_COLLISION", "0").lower() in {"1", "true", "yes"}:
        raise ValueError("Frozen episode protocol requires current physical collisions")
    source = yaml.safe_load(Path(args.config).read_text())
    if "defaults" in source or "extends" in source:
        raise ValueError("Frozen episode protocol cannot inherit another configuration")
    config_path = Path(args.config).resolve().parent / protocol["environment"]
    return load_environment(config_path)


def protocol_policy(args):
    protocol = getattr(args, "episode_protocol", None)
    if not protocol:
        return None
    return load_environment(Path(args.config).resolve().parent / protocol["policy"])
