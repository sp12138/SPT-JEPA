"""Check train/plan imports, configs, and a few verified source video frames."""

import importlib
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("DATASET_DIR", str(REPO / ".tmp" / "unused_setup_data"))

import torch
import torchvision
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def source_revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=True)
    # The reproduction runs used Python 3.10, torch 2.3.0 and torchvision 0.18.0 in .venv-lpwm; other versions
    # may work but are not what the recorded results came from.
    for label, found, wanted in (("python", f"{sys.version_info[0]}.{sys.version_info[1]}", "3.10"),
                                 ("torch", torch.__version__.split("+")[0], "2.3.0"),
                                 ("torchvision", torchvision.__version__.split("+")[0], "0.18.0")):
        if found != wanted:
            print(f"WARNING {label} {found} differs from the version of the reproduction runs ({wanted})", flush=True)

    modules = [
        "train", "plan", "datasets.pusht_dset", "datasets.wall_dset", "models.paper_faithful",
        "env.pusht.pusht_wrapper", "env.wall.wall_env_wrapper",
        "planning.cem", "planning.gd", "planning.mpc", "planning.evaluator",
        "models.vit_encoder", "models.infojepa_modules", "models.update_mask",
        "models.visual_world_model", "models.vqvae", "models.proprio",
    ]
    for name in modules:
        importlib.import_module(name)
        print(f"IMPORT_OK {name}", flush=True)

    # Decode only the first three frames of one source video per original
    # split. This exercises the native Decord library and its torch bridge
    # without constructing or scanning the training datasets.
    import decord
    decord.bridge.set_bridge("torch")
    data_root = Path(os.environ.get(
        "LPWM_DECODE_DATA_ROOT",
        str(Path(os.environ["DATASET_DIR"]) / "pusht_noise"),
    ))
    video_checks = []
    for split in ("train", "val"):
        video = data_root / split / "obses" / "episode_000.mp4"
        if not video.is_file():
            print(f"DECORD_DECODE_SKIPPED {split}: {video} not found (set DATASET_DIR to the data root)", flush=True)
            continue
        reader = decord.VideoReader(str(video), num_threads=1)
        frame_indices = list(range(min(3, len(reader))))
        assert len(frame_indices) == 3, video
        frames = reader.get_batch(frame_indices)
        assert isinstance(frames, torch.Tensor)
        assert frames.dtype == torch.uint8 and frames.ndim == 4
        assert frames.shape[0] == 3 and frames.shape[-1] == 3
        record = {
            "split": split, "video": str(video),
            "frame_indices": frame_indices, "decoded_shape": list(frames.shape),
            "decoded_dtype": str(frames.dtype),
            "decoded_sha256": hashlib.sha256(frames.numpy().tobytes()).hexdigest(),
        }
        video_checks.append(record)
        print(f"DECORD_DECODE_OK {split} shape={list(frames.shape)}", flush=True)

    with initialize_config_dir(config_dir=str(REPO / "conf"), version_base=None):
        rows = {"floor_only": ["residual=false"],
                "full_method": ["residual=true", "+predictor.output_gate_init=0.1", "+slow_weight=0.01"]}
        for row, overrides in rows.items():
            cfg = compose(config_name="train_paper_faithful", overrides=overrides)
            OmegaConf.to_container(cfg, resolve=True)
            assert cfg.residual == (row == "full_method") and cfg.link.kind == "identity"
            print(f"CONFIG_OK train_paper_faithful {row}", flush=True)
        cfg = compose(config_name="plan_lewm", overrides=["model_name=setup_check"])
        OmegaConf.to_container(cfg, resolve=True)
        print("CONFIG_OK plan_lewm", flush=True)

    # This tiny serialization check verifies the checkpoint policy used by the
    # repository, whose training and planning loaders omit weights_only.
    checkpoint = output / "module_roundtrip.pth"
    module = torch.nn.Linear(2, 2)
    torch.save({"module": module}, checkpoint)
    restored = torch.load(checkpoint, map_location="cpu")
    assert isinstance(restored["module"], torch.nn.Linear)
    print("CHECKPOINT_FULL_MODULE_OK", flush=True)

    metadata = {
        "python": sys.version,
        "python_executable": sys.executable,
        "environment": sys.prefix,
        "hostname": platform.node(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "torch_cuda_build": torch.version.cuda,
        "torch_cuda_arch_list": torch.cuda.get_arch_list(),
        "cuda_device_available_in_cpu_job": torch.cuda.is_available(),
        "source_revision": source_revision(),
        "packages": dict(sorted(
            (dist.metadata["Name"], dist.version)
            for dist in importlib.metadata.distributions()
        )),
        "imported_modules": modules,
        "training_dataset_loaded": False,
        "decord_video_checks": video_checks,
        "decord_wheel_metadata": importlib.metadata.distribution("decord").read_text("WHEEL"),
        "decord_metadata_exception_source": "https://github.com/dmlc/decord/issues/356",
    }
    (output / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("ENVIRONMENT_CHECK_OK", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
