"""Evaluate five signed levels against the external source video."""
import argparse
import hashlib
import csv
import json
from pathlib import Path
from statistics import mean, pstdev

import cv2
import lpips
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoConfig, AutoModel, CLIPModel, CLIPProcessor

HERE = Path(__file__).resolve().parent

CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
VICLIP_SHA = "af9cfba8b30a4d62fec6bf7a033f748514ae86d04bd53b3a47f17dd4c7af2741"

def check(path, expected):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
        actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(f"Checksum mismatch: {path}")

def positions(length, count):
    return np.rint(np.linspace(0, length - 1, count)).astype(int)

def decode(path, group):
    check(path, inputs["groups"][group]["hashes"][path.stem])
    video = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not video.isOpened() or abs(video.get(cv2.CAP_PROP_FPS) - 16) > 0.001:
            raise ValueError(f"Expected a 16 fps clip: {path}")
        while True:
            ok, frame = video.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        video.release()
    if len(frames) != inputs["groups"][group]["frames"] or frames[0].shape != (480, 832, 3):
        raise ValueError(f"Unexpected video dimensions or length: {path}")
    return np.stack(frames)

def frames_for(group):
    return [decode(ROOT / group / f"{stem}.mp4", group) for stem in CONFIG["files"]]

EPS = 1e-4
LEVELS = [-4, -2, 0, 2, 4]
DEVICE = "cuda"


def video_encoder():
    base = VICLIP_DIR
    check(base / "model.safetensors", VICLIP_SHA)
    check(base / "bpe_simple_vocab_16e6.txt.gz", "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a")
    cfg = AutoConfig.from_pretrained(base, trust_remote_code=True, local_files_only=True)
    cfg.tokenizer_path = str((base / "bpe_simple_vocab_16e6.txt.gz").resolve())
    return AutoModel.from_pretrained(base, config=cfg, trust_remote_code=True, local_files_only=True).to(DEVICE).eval()


def video_scores(model, clips, texts, indices):
    words = torch.cat([model.get_text_features(t, model.tokenizer) for t in texts])
    mu = torch.tensor([.485, .456, .406], device=DEVICE).view(1, 1, 3, 1, 1)
    sd = torch.tensor([.229, .224, .225], device=DEVICE).view(1, 1, 3, 1, 1)
    rows = []
    for clip in clips:
        rgb = np.stack([cv2.resize(clip[i], (224, 224), interpolation=cv2.INTER_CUBIC) for i in indices])
        x = torch.from_numpy(rgb).to(DEVICE).permute(0, 3, 1, 2)[None].float() / 255
        v = model.get_vid_features((x - mu) / sd)
        rows.append((F.normalize(v.float()) @ F.normalize(words.float()).T)[0].cpu().numpy())
    return np.stack(rows)


def image_scores(model, processor, clips, texts, indices):
    tokens = processor(text=texts, padding=True, return_tensors="pt").to(DEVICE)
    words = F.normalize(model.get_text_features(**tokens).float())
    rows = []
    for clip in clips:
        images = [Image.fromarray(clip[i]) for i in indices]
        batch = processor(images=images, return_tensors="pt").to(DEVICE)
        features = F.normalize(model.get_image_features(**batch).float())
        rows.append((features @ words.T).mean(0).cpu().numpy())
    return np.stack(rows)


def lpips_input(frames):
    x = torch.from_numpy(frames).to(DEVICE).permute(0, 3, 1, 2).float()
    return F.interpolate(x, (256, 256), mode="bilinear", align_corners=False, antialias=True) / 127.5 - 1


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def main():
    options = dict(revision=CONFIG["clip_revision"], local_files_only=True)
    image_model = CLIPModel.from_pretrained(CONFIG["clip"], use_safetensors=False, **options).to(DEVICE).eval()
    processor = CLIPProcessor.from_pretrained(CONFIG["clip"], **options)
    motion_model = video_encoder()
    distance = lpips.LPIPS(net="alex", version="0.1", verbose=False).to(DEVICE).eval()
    summaries, levels, audit = [], [], {}
    assert CONFIG["weights"] == LEVELS and CONFIG["files"] == ["s-4", "s-2", "s+0", "s+2", "s+4"]
    for group, spec in CONFIG["groups"].items():
        source = decode(ROOT / group / "source.mp4", group)
        clips = frames_for(group)
        assert all(c.shape == source.shape for c in clips)
        texts = spec["positive"] + spec["negative"]
        split = len(spec["positive"])
        dynamic = spec["kind"] == "dynamic"
        indices = positions(len(source), 8 if dynamic else 5)
        scores = (video_scores(motion_model, clips, texts, indices) if dynamic else
                  image_scores(image_model, processor, clips, texts, indices))
        anchors = scores[:, 0].astype(float)
        pos = scores[:, :split].mean(1).astype(float)
        neg = scores[:, split:].mean(1).astype(float)
        distances = []
        for scale, clip, a, p, n in zip(LEVELS, clips, anchors, pos, neg):
            per_frame = []
            for start in range(0, len(source), 8):
                sl = slice(start, start + 8)
                per_frame.extend(distance(lpips_input(source[sl]), lpips_input(clip[sl])).flatten().tolist())
            assert len(per_frame) == len(source)
            distances.append(mean(per_frame))
            levels.append(dict(group=group, scale=scale, A=a, P=p, N=n, LPIPS=distances[-1]))
        cr = ((pos[-1] - pos[0]) + (neg[0] - neg[-1])) / 2
        delta = np.diff(anchors)
        mono = float((delta > EPS).mean())
        csm = pstdev(delta.tolist())
        sp = mean(distances)
        summaries.append(dict(group=group, kind=spec["kind"], CR=cr, Mono=mono, CSM=csm,
                              LPIPS=sp, Overall=cr*mono/(1+csm+sp)))
        audit[group] = dict(positive=spec["positive"], negative=spec["negative"], anchor=texts[0],
                            semantic_frame_indices=indices.tolist(), lpips_frames_per_clip=len(source),
                            semantic_similarity="cosine", epsilon=EPS, lpips_reference="full source frames")
        print(group, summaries[-1], flush=True)
    write_csv("scores.csv", summaries)
    write_csv("per_level.csv", levels)
    (OUT / "protocol.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", required=True, type=Path)
    parser.add_argument("--viclip-dir", required=True, type=Path)
    parser.add_argument("--inputs", type=Path, default=HERE / "inputs.json")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    ROOT, VICLIP_DIR, OUT = args.videos, args.viclip_dir, args.out
    inputs = json.loads(args.inputs.read_text(encoding="utf-8-sig"))
    OUT.mkdir(parents=True, exist_ok=True)
    main()
