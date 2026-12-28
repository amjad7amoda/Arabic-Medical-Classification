"""Build the wheel and ZIP in a staging directory. Never include competition data."""

import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
NAME = f"medical-question-classifier-v{VERSION}"
# Pin tokenizer snapshots used during training. Local copies take precedence.
SNAPSHOTS = {
    "aubmindlab/bert-base-arabertv02": "016fb9d6768f522a59c6e0d2d5d5d43a4e1bff60",
    "UBC-NLP/MARBERTv2": "fe88db9db8ccdb0c4e1627495f405c44a5f89066",
    "CAMeL-Lab/bert-base-arabic-camelbert-mix": "9be352797bdf28a9ae21e2ae582aaaca7abdb22d",
}
DOCS = [
    "README.md", "docs/images/interface.png", "LICENSE", "THIRD_PARTY.md",
    "licenses/AraBERT.txt", "licenses/Apache-2.0.txt",
]


def model_files():
    from huggingface_hub import hf_hub_download

    models = ROOT / "trained_models"
    for repo, revision in SNAPSHOTS.items():
        tag = repo.split("/")[1]
        checkpoint = models / f"{tag}_best.pt"
        yield checkpoint, checkpoint.name
        assets = ["config.json", "vocab.txt", "special_tokens_map.json", "tokenizer_config.json"]
        if repo.startswith("aubmindlab/"):
            assets.append("tokenizer.json")
        for filename in assets:
            source = models / tag / filename
            if not source.exists():
                source = Path(hf_hub_download(repo, filename, revision=revision))
            yield source, f"{tag}/{filename}"


def build(stage):
    # Build from a clean copy so stale build/lib files cannot leak into the wheel.
    project = stage / "project"
    for name in DOCS + ["pyproject.toml"]:
        (project / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, project / name)
    shutil.copytree(ROOT / "src/medical_question_classifier", project / "src/medical_question_classifier",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                    "--wheel-dir", str(stage), str(project)], check=True)
    wheel, = stage.glob("*.whl")
    archive = stage / f"{NAME}.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=1) as out:
        for name in DOCS:
            out.write(ROOT / name, f"{NAME}/{name}")
        for name in ("bootstrap.py", "constraints.txt", "start-linux.sh", "start-windows.cmd"):
            out.write(ROOT / "release" / name, f"{NAME}/{name}")
        out.write(wheel, f"{NAME}/{wheel.name}")
        out.writestr(f"{NAME}/trained_models/bundled", VERSION)
        for source, name in model_files():
            if not source.stat().st_size:
                raise ValueError(f"Empty model file: {source}")
            out.write(source, f"{NAME}/trained_models/{name}")
    with ZipFile(archive) as check:
        bad = check.testzip()
        if bad:
            raise ValueError(f"Corrupt ZIP member: {bad}")
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    checksum = stage / f"{archive.name}.sha256"
    checksum.write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    for artifact in (wheel, archive, checksum):
        print(artifact.name, artifact.stat().st_size)
        artifact.replace(DIST / artifact.name)


if __name__ == "__main__":
    DIST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DIST) as temp:
        build(Path(temp))
