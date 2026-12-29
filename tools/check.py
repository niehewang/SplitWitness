"""Run the source-only checks locally without fetching any model or dataset."""
from pathlib import Path
import os
import subprocess
import sys

from release_audit import audit, ROOT


def main():
    if not __debug__:
        raise RuntimeError("Use standard Python with assertions enabled")
    audit()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env.pop("PYTHONPATH", None)
    for command in (("reproducibility/run.py", "plan"), ("reproducibility/test_cli.py", "-v"),
                    ("src/mark.py",), ("src/extract.py",), ("src/detector.py",)):
        subprocess.run([sys.executable, "-B", "-X", "utf8", *command], check=True,
                       env=env, cwd=ROOT, timeout=180)
    print("Local checks complete")


if __name__ == "__main__":
    main()
