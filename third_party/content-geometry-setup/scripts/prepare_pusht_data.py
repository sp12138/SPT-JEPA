#!/usr/bin/env python3
"""Download the pinned, unmodified DINO-WM PushT archive, verify it and unpack it to $DATASET_DIR/pusht_noise.

Usage: DATASET_DIR=/path/to/data python scripts/prepare_pusht_data.py   (or --output-dir /path/to/data)
The archive is 2.8 GB (2,785,304,515 bytes); keep room for it and for the unpacked data. Needs network access; no GPU.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import sys
import time
import urllib.error
import urllib.request
import zipfile

SOURCE_URL = "https://osf.io/download/k2d8w/"
SOURCE_API = "https://api.osf.io/v2/files/678ac7164c237c16bedd6129/"
SOURCE_SHA256 = "442f5dee246edf670964ed7bdecd248683cd6d00580fa0e4d458abb53f92da08"
SOURCE_BYTES = 2785304515
LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run_context():
    """Where the preparation ran (recorded in the provenance record)."""
    return {"host": socket.gethostname().split(".")[0], "python": sys.executable, "python_prefix": sys.prefix}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(partial):
    for attempt in range(1, 4):
        offset = partial.stat().st_size if partial.exists() else 0
        if offset == SOURCE_BYTES:
            return
        request = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "pusht-data-setup/1.0"})
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                resume = offset > 0 and response.status == 206
                if resume and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                    raise RuntimeError("Download server returned an unexpected resume range")
                if not resume:
                    offset = 0
                started = time.monotonic()
                last_report = started
                received = 0
                with partial.open("ab" if resume else "wb") as target:
                    while chunk := response.read(4 * 1024 * 1024):
                        target.write(chunk)
                        received += len(chunk)
                        now = time.monotonic()
                        if now - last_report >= 20:
                            print(json.dumps({"stage": "download", "bytes": offset + received,
                                              "total_bytes": SOURCE_BYTES,
                                              "MiB_per_second": round(received / (now - started) / 2**20, 2)}), flush=True)
                            last_report = now
            if partial.stat().st_size != SOURCE_BYTES:
                raise RuntimeError("Downloaded byte count differs from the pinned source")
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            print(json.dumps({"stage": "download_retry", "attempt": attempt,
                              "error_type": type(error).__name__}), flush=True)
            if attempt == 3:
                raise RuntimeError("Download failed after three attempts") from None
            time.sleep(5)


def verify_layout(root):
    import pickle
    import torch
    result = {}
    for split in ("train", "val"):
        folder = root / split
        required = ("states.pth", "rel_actions.pth", "velocities.pth", "seq_lengths.pkl")
        missing = [name for name in required if not (folder / name).is_file()]
        if missing:
            raise RuntimeError(f"Missing original {split} files: {missing}")
        with (folder / "seq_lengths.pkl").open("rb") as stream:
            lengths = pickle.load(stream)
        shapes = {}
        for name in required[:3]:
            tensor = torch.load(folder / name, map_location="cpu", weights_only=True)
            shapes[name] = list(tensor.shape)
            if tensor.shape[0] != len(lengths):
                raise RuntimeError(f"{split}/{name} episode count differs from seq_lengths")
            if tensor.shape[1] < max(lengths):
                raise RuntimeError(f"{split}/{name} is shorter than a recorded episode")
            del tensor
        expected = [folder / "obses" / f"episode_{i:03d}.mp4" for i in range(len(lengths))]
        if any(not path.is_file() or path.stat().st_size == 0 for path in expected):
            raise RuntimeError(f"{split} is missing nonempty original episode videos")
        result[split] = {"episodes": len(lengths), "min_sequence_length": int(min(lengths)),
                         "max_sequence_length": int(max(lengths)),
                         "frames": int(sum(lengths)), "tensor_shapes": shapes,
                         "expected_videos_present": len(expected)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path(os.environ["DATASET_DIR"]) if os.environ.get("DATASET_DIR") else None,
                        help="dataset root; pusht_noise/ is created inside it (default: $DATASET_DIR)")
    parser.add_argument("--record", type=Path, help="provenance record (default: <output-dir>/data_setup.json)")
    args = parser.parse_args()
    if args.output_dir is None:
        parser.error("set DATASET_DIR or pass --output-dir")
    output = args.output_dir.resolve()
    record_path = args.record or output / "data_setup.json"
    context = run_context()
    archive = output / "archives/pusht_noise.zip"
    scratch = output / ".download"
    scratch.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    record = {"status": "running", "started_at": stamp(), "context": context,
              "source": {"project": "DINO-WM", "project_url": "https://osf.io/bmw48/",
                         "official_code": "https://github.com/gaoyuezhou/dino_wm",
                         "url": SOURCE_URL, "metadata_url": SOURCE_API,
                         "sha256": SOURCE_SHA256, "bytes": SOURCE_BYTES,
                         "license": "CC BY 4.0", "license_url": LICENSE_URL},
              "archive": str(archive), "dataset_dir": str(output),
              "script_sha256": sha256(Path(__file__)),
              "command": sys.argv, "split_policy": "Original train and val directories, unchanged"}
    save(record_path, record)
    try:
        print(json.dumps({"stage": "start", "context": context, "source_bytes": SOURCE_BYTES}), flush=True)
        if archive.exists():
            if archive.stat().st_size != SOURCE_BYTES or sha256(archive) != SOURCE_SHA256:
                raise RuntimeError("Existing archive does not match the pinned source; preserved for inspection")
        else:
            partial = scratch / "pusht_noise.zip.part"
            download(partial)
            print(json.dumps({"stage": "checksum"}), flush=True)
            if sha256(partial) != SOURCE_SHA256:
                raise RuntimeError("SHA256 mismatch; incomplete download preserved")
            archive.parent.mkdir(parents=True, exist_ok=True)
            partial.replace(archive)
        record["archive_verified_at"] = stamp()
        record["status"] = "extracting"
        save(record_path, record)
        destination = output / "pusht_noise"
        if not destination.exists():
            staging = scratch / ("extract_" + str(os.getpid()))
            staging.mkdir(exist_ok=True)
            with zipfile.ZipFile(archive) as zipped:
                infos = zipped.infolist()
                for info in infos:
                    target = staging / info.filename
                    if not target.resolve().is_relative_to(staging.resolve()) or stat.S_ISLNK(info.external_attr >> 16):
                        raise RuntimeError("Archive contains unsafe paths or symbolic links")
                record["archive_members"] = len(infos)
                record["extracted_bytes"] = sum(info.file_size for info in infos)
                save(record_path, record)
                print(json.dumps({"stage": "extract", "members": len(infos),
                                  "uncompressed_bytes": record["extracted_bytes"]}), flush=True)
                zipped.extractall(staging)
            candidates = [staging / "pusht_noise", staging / "data/pusht_noise", staging]
            found = [path for path in candidates if (path / "train").is_dir() and (path / "val").is_dir()]
            if len(found) != 1:
                raise RuntimeError("Archive layout is not the expected original train/val layout")
            found[0].rename(destination)
        record["status"] = "validating"
        save(record_path, record)
        record["validation"] = verify_layout(destination)
        provenance = {key: record[key] for key in ("source", "archive", "split_policy", "validation")}
        provenance["prepared_at"] = stamp()
        save(output / "provenance.json", provenance)
        record["status"] = "complete"
        record["completed_at"] = stamp()
        save(record_path, record)
        print(json.dumps({"stage": "complete", "dataset_dir": str(output),
                          "validation": record["validation"]}), flush=True)
    except Exception as error:
        record["status"] = "failed"
        record["failed_at"] = stamp()
        record["error_type"] = type(error).__name__
        record["error"] = str(error) if not isinstance(error, urllib.error.URLError) else "Network request failed"
        save(record_path, record)
        print(json.dumps({"stage": "failed", "error_type": record["error_type"],
                          "error": record["error"]}), flush=True)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
