"""Install and verify the external, pinned HumanL5Circuit model."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


UPSTREAM_URL = "https://github.com/agmccrei/HumanL5Circuit_AGM2022.git"
UPSTREAM_COMMIT = "20223b6f30b038e38b3e8edc4eabbadb36a88d9d"
MODELDB_COMMIT = "82cdd91bc93942ba19315371330a2412e064baf5"
CIRCUIT_DIR = "L5Circuit/default_circuit"
ROOT = Path(__file__).resolve().parents[3]


def checkout_path(path=None) -> Path:
    return Path(path or os.environ.get("HUMAN_L5_MODEL_DIR") or ROOT / ".build/human-l5-model").resolve()


def _git(path, *args):
    return subprocess.run(
        ["git", "-C", str(path), *args],
        check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"},
    ).stdout.strip()


def model_directory(path=None) -> Path:
    """Return the original default-circuit directory from a verified checkout."""
    checkout = checkout_path(path)
    command = "python -m setup.circuits.HumanL5.assets"
    try:
        revision = _git(checkout, "rev-parse", "--verify", "HEAD")
        top = _git(checkout, "rev-parse", "--show-toplevel")
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(f"Human L5 assets unavailable at {checkout}. Install with {command}.") from error
    if Path(top) != checkout or revision != UPSTREAM_COMMIT:
        raise ValueError(f"Expected Human L5 checkout {UPSTREAM_COMMIT} at {checkout}.")
    if _git(checkout, "status", "--porcelain", "--untracked-files=all", "--", CIRCUIT_DIR, "LICENSE"):
        raise ValueError(f"Human L5 model files differ from {UPSTREAM_COMMIT} at {checkout}.")
    return checkout / CIRCUIT_DIR


def mechanism_hashes(model: Path) -> dict[str, str]:
    """Independently compare the original source files with the shared build inputs."""
    def hashes(directory):
        return {file.name: sha256(file.read_bytes()).hexdigest()
                for file in sorted(directory.glob("*.mod"))}

    original = hashes(model / "mod")
    shared = hashes(ROOT / "setup/circuits/L23Net/mod")
    if len(original) != 17 or original != shared:
        mismatch = sorted(name for name in original.keys() | shared.keys()
                          if original.get(name) != shared.get(name))
        raise ValueError(f"L5 and L23Net mechanism sources differ: {mismatch}")
    return original


def install(path=None) -> Path:
    destination = checkout_path(path)
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="human-l5-install-", dir=destination.parent) as temp:
            checkout = Path(temp)
            _git(checkout, "init", "--quiet")
            _git(checkout, "fetch", "--depth=1", UPSTREAM_URL, UPSTREAM_COMMIT)
            _git(checkout, "checkout", "--quiet", "--detach", "FETCH_HEAD")
            mechanism_hashes(model_directory(checkout))
            checkout.rename(destination)
    model = model_directory(destination)
    mechanism_hashes(model)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=None)
    options = parser.parse_args()
    model = install(options.destination)
    print(json.dumps({
        "model_directory": str(model),
        "upstream_commit": UPSTREAM_COMMIT,
        "modeldb_commit": MODELDB_COMMIT,
        "mechanisms_sha256": mechanism_hashes(model),
    }, indent=2))


if __name__ == "__main__":
    main()
