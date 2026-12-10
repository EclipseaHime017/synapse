"""Restore the 4090's losslessly packed first shard to tmpfs after a reboot, offline."""
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

FIRST = "model-00001-of-00003.safetensors"
SHA256 = "349972cebff443030e9e96e1e930d7230979c6961cf046fa29fc580e4bcf49a6"
SIZE = 4_994_850_880


def ensure_local_shard(model_dir):
    shard = model_dir / FIRST
    if shard.is_file():
        return
    archive = model_dir.parent / (FIRST + ".zst")
    if not archive.is_file():
        raise FileNotFoundError(f"Missing {shard} and {archive}. Download the pinned checkpoint in report.md.")
    with (model_dir.parent / ".restore.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if shard.is_file():
            return
        if shutil.disk_usage("/dev/shm").free <= SIZE:
            raise OSError("The first model shard needs 4.66 GiB free in /dev/shm.")
        private = Path(tempfile.mkdtemp(prefix="supermimic-qwen3b-", dir="/dev/shm"))
        restored = private / FIRST
        try:
            with restored.open("xb") as fp:
                subprocess.run(["zstd", "-dc", "--", str(archive)], stdout=fp, check=True)
            with restored.open("rb") as fp:
                if restored.stat().st_size != SIZE or hashlib.file_digest(fp, "sha256").hexdigest() != SHA256:
                    raise ValueError("Restored shard differs from the pinned Hugging Face blob.")
            temp_link = model_dir / (FIRST + f".link-{os.getpid()}")
            temp_link.symlink_to(restored)
            temp_link.replace(shard)
        except BaseException:
            restored.unlink(missing_ok=True)
            private.rmdir()
            raise

