#!/usr/bin/env python3
"""Build multi-style `style_vectors.npy` and update `config.json` from reference clips.

Expected layout under `--refs-dir` (default: `<repo>/data/style_refs`):
  Happy/fem_asu_*.ogg
  Relieved/fem_asu_*.ogg
  Shy/fem_asu_*.ogg
  Pout/fem_asu_*.ogg
  Sad/fem_asu_*.ogg

Requires `pyannote.audio`, `librosa`, `pyloudnorm`, and `torch` (the SBV2 training env).
Preserves index 0 (`Neutral`) from the existing `style_vectors.npy` (or `--neutral-npy`)
so the full-dataset neutral centroid remains unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REFS_DIR = REPO_ROOT / "data" / "style_refs"
DEFAULT_MODEL_DIR = REPO_ROOT / "model_assets" / "asu"
DEFAULT_STYLE_ORDER = ["Neutral", "Happy", "Relieved", "Shy", "Pout", "Sad"]
AUDIO_EXTS = {".ogg", ".wav", ".flac", ".mp3"}


def build_style_vectors(
    refs_dir: Path = DEFAULT_REFS_DIR,
    model_dir: Path = DEFAULT_MODEL_DIR,
    neutral_npy: Path | None = None,
) -> tuple[Path, Path]:
    import librosa
    import pyloudnorm as pyln
    import torch
    from pyannote.audio import Inference, Model

    neutral_src = neutral_npy or (model_dir / "style_vectors.npy")
    orig_vecs = np.load(neutral_src)
    if orig_vecs.ndim != 2 or orig_vecs.shape[1] != 256:
        raise ValueError(f"Unexpected Neutral style_vectors shape: {orig_vecs.shape}")
    neutral_vec = orig_vecs[0].astype(np.float32)

    # Order subdirectories according to DEFAULT_STYLE_ORDER first, then alphabetical.
    subdirs = [d for d in refs_dir.iterdir() if d.is_dir()]
    order_rank = {name: i for i, name in enumerate(DEFAULT_STYLE_ORDER)}
    subdirs.sort(key=lambda d: (order_rank.get(d.name, 999), d.name))

    model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
    inference = Inference(model, window="whole")
    meter = pyln.Meter(44100, block_size=0.400)

    names = ["Neutral"]
    vectors = [neutral_vec]

    for sdir in subdirs:
        audio_files = sorted(
            p for p in sdir.iterdir() if p.is_file() and p.suffix.lower() in AUDIO_EXTS
        )
        if not audio_files:
            continue
        embs = []
        for path in audio_files:
            wav, sr = librosa.load(str(path), sr=44100)
            loudness = meter.integrated_loudness(wav)
            wav_norm = pyln.normalize.loudness(wav, loudness, -23.0).astype(np.float32)
            emb = np.asarray(
                inference({"waveform": torch.from_numpy(wav_norm).unsqueeze(0), "sample_rate": sr}),
                dtype=np.float32,
            )
            if emb.shape != (256,) or not np.isfinite(emb).all():
                raise ValueError(f"Invalid embedding for {path}: shape={emb.shape}")
            np.save(path.with_name(f"{path.name}.npy"), emb)
            embs.append(emb)
        centroid = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
        names.append(sdir.name)
        vectors.append(centroid)
        print(f"[build_style_vectors] {sdir.name}: {len(embs)} clips, norm={np.linalg.norm(centroid):.4f}")

    stacked = np.stack(vectors, axis=0).astype(np.float32)
    out_npy = model_dir / "style_vectors.npy"
    np.save(out_npy, stacked)

    cfg_path = model_dir / "config.json"
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    cfg["data"]["num_styles"] = len(names)
    cfg["data"]["style2id"] = {name: i for i, name in enumerate(names)}
    with open(cfg_path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    print(f"[build_style_vectors] saved {stacked.shape} to {out_npy} and updated {cfg_path}")
    return out_npy, cfg_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-style style_vectors.npy from reference clips.")
    parser.add_argument("--refs-dir", type=Path, default=DEFAULT_REFS_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--neutral-npy", type=Path, default=None)
    args = parser.parse_args()
    build_style_vectors(args.refs_dir, args.model_dir, args.neutral_npy)


if __name__ == "__main__":
    main()
