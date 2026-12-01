"""Run the four-phrase MicroDuck training, evaluation or music-video workflow."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parent / "ode"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, help="path to the Pollen Robotics microduck_rl checkout")
    parser.add_argument("--output-dir", type=Path, help="experiment directory (default: runs/)")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("train", help="train the phrases, closing cadence and balance in sequence")
    commands.add_parser("evaluate", help="run eight independent simulations with the selected policy")
    render = commands.add_parser("render", help="record the piece with stereo audio")
    render.add_argument("--seed", type=int, default=901)
    render.add_argument("--preview", action="store_true", help="render one still instead of the full video")
    args = parser.parse_args()
    env = os.environ.copy()
    if args.upstream:
        env["MICRODUCK_RL_DIR"] = str(args.upstream.expanduser().resolve())
    if args.output_dir:
        env["MICRODUCK_RUNS"] = str(args.output_dir.expanduser().resolve())
    if args.action == "render":
        steps = [["performance.py", "--suite", "--seed", str(args.seed)]]
        if args.preview:
            steps[0].append("--preview")
    elif args.action == "evaluate":
        steps = [["suite.py", "evaluate"]]
    else:
        steps = [["suite.py", stage] for stage in ("train", "cadence", "balance")]
    for script, *options in steps:
        subprocess.run([sys.executable, "-u", str(CODE / script), *options], env=env, check=True)


if __name__ == "__main__":
    main()
