"""Where the server keeps its detection and attack history between rounds."""

from plato.config import Config
from plato.utils.checkpoint_paths import checkpoint_name, checkpoint_path


def state_path(name: str) -> str:
    """Return this run's file. Resuming keeps the session ID; a new run gets its own."""
    params = Config().params
    filename = checkpoint_name("detector", params["session_id"], name, suffix=".pkl")
    return checkpoint_path(params["checkpoint_path"], filename)
