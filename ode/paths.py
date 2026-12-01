"""Locate the pinned external simulator and keep generated runs separate from presets."""
import importlib.util
import os
from functools import cache
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("MICRODUCK_RUNS", PROJECT / "runs")).expanduser().resolve()
UPSTREAM = Path(os.environ.get("MICRODUCK_RL_DIR", PROJECT / "deps" / "microduck_rl")).expanduser().resolve()
SCENE = UPSTREAM / "src/mjlab_microduck/robot/microduck/scene.xml"


def input_file(output_dir, name):
    trained = output_dir / name
    return trained if trained.is_file() else PROJECT / "presets" / output_dir.name / name


@cache
def simulation_adapter():
    script = UPSTREAM / "scripts" / "infer_policy.py"
    if not script.is_file() or not SCENE.is_file():
        raise FileNotFoundError(
            f"MicroDuck simulator files are missing under {UPSTREAM}. "
            "Follow the upstream checkout instructions in README.md or set MICRODUCK_RL_DIR."
        )
    spec = importlib.util.spec_from_file_location("pollen_microduck_infer_policy", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
