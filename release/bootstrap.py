"""Install the CPU release once, then start the application locally."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ENV = HERE / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
LOCK = HERE / "constraints.txt"


def supported():
    return sys.version_info[:2] in {(3, 11), (3, 12)} and sys.maxsize > 2**32


def main():
    if not supported():
        raise SystemExit("Use 64-bit Python 3.12 or 3.11.")
    if sys.argv[1:] == ["--probe"]:
        return
    os.chdir(HERE)
    os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    if not PYTHON.exists():
        subprocess.run([sys.executable, "-I", "-m", "venv", str(ENV)], check=True)
    python = [str(PYTHON), "-I"]
    if subprocess.call([*python, str(Path(__file__).resolve()), "--probe"]):
        raise SystemExit("Incompatible .venv. Rename it and start again.")

    # The scripts can also run from the source checkout after building dist/.
    root = HERE
    dist = HERE
    if HERE.name == "release" and (HERE.parent / "pyproject.toml").is_file():
        root, dist = HERE.parent, HERE.parent / "dist"
    wheels = list(dist.glob("medical_question_classifier-*-py3-none-any.whl"))
    if len(wheels) != 1:
        raise SystemExit("Expected one application wheel. Extract the full ZIP or rebuild dist/.")
    wheel = wheels[0]
    marker = ENV / "installed.sha256"
    version = hashlib.sha256(wheel.read_bytes() + LOCK.read_bytes()).hexdigest()
    pip = [*python, "-m", "pip"]
    if not marker.exists() or marker.read_text() != version:
        torch = next(line for line in LOCK.read_text().splitlines() if line.startswith("torch=="))
        subprocess.run([*pip, "install", "--no-deps", "--index-url",
                        "https://download.pytorch.org/whl/cpu", torch], check=True)
        # Replacing a release with a rebuilt wheel of the same version must update its code.
        subprocess.run([*pip, "install", "--no-deps", "--force-reinstall", str(wheel)], check=True)
        subprocess.run([*pip, "install", "-c", str(LOCK), str(wheel)], check=True)
        subprocess.run([*pip, "check"], check=True)
        marker.write_text(version)
    if root == HERE:
        os.environ["HF_HUB_OFFLINE"] = "1"
    command = [*python, "-m", "medical_question_classifier",
               "--models-dir", str(root / "trained_models"), *sys.argv[1:]]
    if os.name == "nt":
        raise SystemExit(subprocess.call(command))
    os.execv(python[0], command)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Startup failed: {error}. Check Python, venv, pip and README.md.") from error
