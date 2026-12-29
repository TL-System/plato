"""Where a client keeps its private state between rounds."""

from pathlib import Path

from plato.config import Config
from plato.utils.checkpoint_paths import checkpoint_name, checkpoint_path


def private_state_path(
    method: str,
    client_id: int,
    state: str,
    *,
    suffix: str = ".pth",
    root: str | None = None,
) -> str:
    """Resolve one client's state file for the current run and method."""
    params = Config().params
    session = params.get("session_id")
    # An edge server builds its trainer before the central server sends the ID.
    folder = Path("private", checkpoint_name(session) if session else "")
    filename = checkpoint_name(
        Config().trainer.model_name, client_id, state, suffix=suffix
    )
    path = checkpoint_path(
        root or params["model_path"], folder / checkpoint_name(method) / filename
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return path
