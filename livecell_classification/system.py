"""System specification and Git provenance logging for reproducibility."""

from __future__ import annotations

import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import timm
import torch
import torchvision


def _run_cmd(cmd, cwd: Optional[Path] = None) -> Optional[str]:
    try:
        return subprocess.check_output(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            stderr=subprocess.STDOUT,
            text=True,
        ).strip()
    except Exception:
        return None


def get_git_provenance(repo_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """Capture Git commit hash, branch name, and dirty status cleanly."""
    root = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parent.parent
    commit = _run_cmd(["git", "rev-parse", "HEAD"], cwd=root)
    branch = _run_cmd(["git", "branch", "--show-current"], cwd=root)
    status = _run_cmd(["git", "status", "--porcelain"], cwd=root)
    return {
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": bool(status) if status is not None else None,
    }


def log_system_spec(**extra: Any) -> Dict[str, Any]:
    """Collect hardware and software information for experiment logs.

    Any keyword arguments are merged into the returned dict (e.g.
    ``amp_enabled=True``, ``llrd_factor=0.85``).
    """
    spec: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "host": platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": torchvision.__version__,
        "timm": timm.__version__,
        "cuda_version": str(torch.version.cuda),
        "cudnn_version": torch.backends.cudnn.version(),
        **get_git_provenance(),
    }

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        spec["gpu_name"] = props.name
        spec["gpu_total_memory_gb"] = round(props.total_memory / (1024 ** 3), 2)
        drv = _run_cmd(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
        if drv:
            spec["nvidia_driver"] = drv.splitlines()[0].strip()

    spec.update(extra)
    return spec
