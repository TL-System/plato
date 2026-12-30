"""Train a Favor DDQN agent across sequential Plato episodes."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from favor_server import resolve_agent_dir

from plato.config import Config


def resolve_episodes(favor_cfg: Any, override: int | None) -> int:
    """Validate training mode and return how many episodes to run."""
    mode = str(favor_cfg.get("mode", "eval")).lower()
    if mode != "train":
        raise ValueError(
            f"train_agent.py requires server.favor.mode = 'train', got {mode!r}."
        )
    episodes = override if override is not None else int(favor_cfg.get("episodes", 25))
    if episodes <= 0:
        raise ValueError("episodes must be positive.")
    return episodes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run sequential Favor RL training episodes with Plato."
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default=str(Path(__file__).resolve().parent / "favor_MNIST_train.toml"),
        help="Training configuration file.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Number of episodes to run (defaults to server.favor.episodes).",
    )
    parser.add_argument("-b", "--base", type=str, default=None, help="Plato base path.")
    parser.add_argument("-p", "--port", type=int, default=None, help="Server port.")
    parser.add_argument("-u", "--cpu", action="store_true", help="Force CPU.")
    parser.add_argument("-m", "--mps", action="store_true", help="Force MPS.")
    parser.add_argument("-l", "--log", type=str, default=None, help="Log level.")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    favor_cfg = Config.load(config_path, base=args.base).server.get("favor", {})
    episodes = resolve_episodes(favor_cfg, args.episodes)

    favor_script = Path(__file__).resolve().parent / "favor.py"
    forwarded = ["-c", str(config_path)]
    for flag, val in (("-b", args.base), ("-p", args.port), ("-l", args.log)):
        if val is not None:
            forwarded.extend([flag, str(val)])
    if args.cpu:
        forwarded.append("--cpu")
    if args.mps:
        forwarded.append("--mps")

    for episode in range(1, episodes + 1):
        print(f"=== Starting Favor episode {episode}/{episodes} ===", flush=True)
        subprocess.run([sys.executable, str(favor_script), *forwarded], check=True)

    state_file = resolve_agent_dir(favor_cfg) / "state.json"
    if state_file.is_file():
        state = json.loads(state_file.read_text(encoding="utf-8"))
        print(
            f"Finished {episodes} episode(s): total_episodes={state['episodes_completed']} "
            f"target_endings={state['target_endings']} "
            f"limit_endings={state['limit_endings']} "
            f"env_steps={state['total_env_steps']} train_steps={state['train_steps']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
