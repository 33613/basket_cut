"""Fast Colab local SSD staging for Google Drive .zip datasets.

Unzipping tens of thousands of small JPEG/PNG crops directly onto Google Drive FUSE
is 50–100x slower than Colab's local NVMe SSD (``/content/local_data``). This helper
copies ``all.zip`` locally and extracts once per Colab session with sentinel caching.
"""

from __future__ import annotations

import json
import shutil
import time
import zipfile
from pathlib import Path


DATASET_FOLDER_NAMES = {
    "team": "E-BARD-TeamAttribution",
    "jnr": "E-BARD-JerseyNumberRecognition",
    "detection": "E-BARD-detection",
    "obj_cls": "E-BARD-ObjectClassification",
}


def stage_ebard_zip_to_local(
    dataset_key: str,
    *,
    drive_datasets_root: str | Path = "/content/drive/MyDrive/Basketball/Datasets",
    local_cache_root: str | Path = "/content/local_data",
    force: bool = False,
) -> Path:
    """Ensure ``all.zip`` for ``dataset_key`` is extracted under ``local_cache_root``."""
    folder_name = DATASET_FOLDER_NAMES.get(dataset_key, dataset_key)
    src_dir = Path(drive_datasets_root) / folder_name
    zip_path = src_dir / "all.zip"
    target_dir = Path(local_cache_root) / folder_name
    sentinel = target_dir / ".staged_ok.json"

    if not zip_path.is_file():
        # Allow running directly against an already-unzipped local directory (e.g. unit tests)
        if target_dir.is_dir() and any(target_dir.iterdir()):
            return target_dir
        if src_dir.is_dir() and any(p.name != "all.zip" and not p.name.startswith(".") for p in src_dir.iterdir()):
            return src_dir
        raise FileNotFoundError(
            f"Cannot find {zip_path}. Please verify Google Drive is mounted at /content/drive."
        )

    src_size = zip_path.stat().st_size
    if sentinel.is_file() and not force:
        try:
            meta = json.loads(sentinel.read_text(encoding="utf-8"))
            if meta.get("zip_size") == src_size:
                return target_dir
        except Exception:
            pass

    target_dir.mkdir(parents=True, exist_ok=True)
    local_zip = target_dir / "_tmp_all.zip"
    t0 = time.perf_counter()
    shutil.copy2(zip_path, local_zip)
    with zipfile.ZipFile(local_zip, "r") as zf:
        zf.extractall(target_dir)
    local_zip.unlink(missing_ok=True)
    elapsed = time.perf_counter() - t0

    sentinel.write_text(
        json.dumps({"dataset": folder_name, "zip_size": src_size, "elapsed_s": round(elapsed, 2)}),
        encoding="utf-8",
    )
    print(f"[stage] {folder_name} ({src_size / 1e6:.1f} MB) extracted to {target_dir} in {elapsed:.1f}s")
    return target_dir
