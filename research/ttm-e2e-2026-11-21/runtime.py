"""Path resolution and run records shared by the 4090 entry points."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
from datetime import datetime
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
DEFAULT_CONFIG = HERE / "host-4090.json"


def configuration(path):
    path = Path(path).resolve(strict=True)
    values = json.loads(path.read_text(encoding="utf-8"))
    # Keep the venv's interpreter symlink; resolving it selects the base installation.
    return {name: (path.parent / Path(value).expanduser()).absolute() for name, value in values.items()}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def gpu():
    fields = "name,utilization.gpu,memory.used,memory.free"
    args = ["nvidia-smi", "-i", "0", "--query-gpu="+fields, "--format=csv,noheader,nounits"]
    name, util, used, free = [s.strip() for s in subprocess.check_output(args,text=True).strip().split(",")]
    return dict(time=datetime.now().astimezone().isoformat(), name=name, utilization_pct=int(util),
                used_mib=int(used), free_mib=int(free))
