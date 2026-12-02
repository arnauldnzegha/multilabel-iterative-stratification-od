"""Download of the Tomato-Village repository (variant C only, at a pinned commit)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

UPSTREAM_URL = "https://github.com/mamta-joshi-gehlot/Tomato-Village"
UPSTREAM_COMMIT = "dfc246014558293987b381c1edb49398d9f570ac"   # commit used to build the published version
VARIANT_C = "Variant-c(Object Detection)"


def _git(args, cwd=None):
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout.strip()


def fetch_upstream(dest: Path, commit: str = UPSTREAM_COMMIT, url: str = UPSTREAM_URL) -> dict:
    """Partial clone (variant C only), then checkout of the requested commit.
    Returns {"path", "commit", "url"}. Reuses an existing clone if it is at the right commit."""
    dest = Path(dest)
    if (dest / ".git").is_dir():
        head = _git(["rev-parse", "HEAD"], cwd=dest)
        if commit in (None, "", head) and (dest / VARIANT_C).is_dir():
            print(f"  Reusing existing clone: {dest} @ {head}")
            return {"path": str(dest), "commit": head, "url": url}
        print(f"  Existing clone is at another commit ({head}): removing it")
        shutil.rmtree(dest)

    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Partial clone of {url} (variant C only, several GB: please wait)...")
    try:
        _git(["clone", "--filter=blob:none", "--no-checkout", "--sparse", url, str(dest)])
        _git(["sparse-checkout", "set", VARIANT_C], cwd=dest)
        if commit:
            try:
                _git(["checkout", commit], cwd=dest)
            except subprocess.CalledProcessError:
                _git(["fetch", "--depth", "1", "origin", commit], cwd=dest)
                _git(["checkout", commit], cwd=dest)
        else:
            _git(["checkout"], cwd=dest)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            "Failed to download Tomato-Village.\n"
            f"Command: {' '.join(e.cmd)}\n{e.stderr}\n"
            "Workaround: clone the repository yourself, then rerun with --upstream-dir PATH_TO_CLONE."
        ) from e
    head = _git(["rev-parse", "HEAD"], cwd=dest)
    return {"path": str(dest), "commit": head, "url": url}


def check_upstream(path: Path) -> Path:
    variant = Path(path) / VARIANT_C
    for sub in ("train/images", "train/yolo", "val/images", "val/yolo"):
        if not (variant / sub).is_dir():
            raise FileNotFoundError(f"Expected folder not found: {variant / sub}")
    return variant


def upstream_commit(path: Path) -> str | None:
    try:
        return _git(["rev-parse", "HEAD"], cwd=path)
    except Exception:  # noqa: BLE001
        return None
