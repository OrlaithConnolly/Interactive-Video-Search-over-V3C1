import argparse
import csv
import io
import os
import re
import zipfile

import numpy as np
import open_clip
import torch
from PIL import Image

THUMBS = os.path.join("assignment2_data", "thumbnails")
MODELS = {
    "b32": ("ViT-B-32", "laion2b_s34b_b79k", ""),
    "siglip": ("ViT-B-16-SigLIP", "webli", "_siglip"),
}
BATCH = 64

IMAGE = re.compile(r"\.(png|jpe?g|webp)$", re.IGNORECASE)
LAST_NUMBER = re.compile(r"(\d+)(?!.*\d)")
shown_example = False


def load_model(name):
    arch, weights, _ = MODELS[name]
    model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=weights)
    model.eval()
    return model, preprocess


def embed_video(zip_path, model, preprocess):
    items = []
    with zipfile.ZipFile(zip_path) as z:
        global shown_example
        for name in z.namelist():
            base = os.path.basename(name)
            if IMAGE.search(base):
                m = LAST_NUMBER.search(IMAGE.sub("", base))
                if m:
                    items.append((int(m.group(1)), name))
        if not shown_example:
            print("Example names in", os.path.basename(zip_path), ":", z.namelist()[:3])
            shown_example = True
        items.sort()
        shots, vectors = [], []
        for i in range(0, len(items), BATCH):
            chunk = items[i:i + BATCH]
            images = [preprocess(Image.open(io.BytesIO(z.read(n))).convert("RGB")) for _, n in chunk]
            with torch.no_grad():
                v = model.encode_image(torch.stack(images))
            # v̂ = v / ‖v‖  (unit length, so cos(a, b) = a · b)
            v = v / v.norm(dim=-1, keepdim=True)
            vectors.append(v.numpy().astype("float32"))
            shots += [s for s, _ in chunk]
    if not shots:
        return [], np.zeros((0, 0), dtype="float32")
    return shots, np.concatenate(vectors)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only do the first N videos (for testing)")
    parser.add_argument("--model", choices=MODELS, default="b32", help="b32 (original) or siglip")
    args = parser.parse_args()
    suffix = MODELS[args.model][2]
    OUT_DIR = "embeddings" + suffix
    print("Model:", MODELS[args.model][0], "-> folder", OUT_DIR)

    os.makedirs(OUT_DIR, exist_ok=True)
    zips = sorted(f for f in os.listdir(THUMBS) if f.endswith(".zip"))
    if args.limit:
        zips = zips[:args.limit]

    model, preprocess = load_model(args.model)
    for k, zname in enumerate(zips, start=1):
        v3c_id = zname[:-4]
        out = os.path.join(OUT_DIR, v3c_id + ".npz")
        if os.path.exists(out) and len(np.load(out)["shots"]) > 0:
            continue
        shots, vecs = embed_video(os.path.join(THUMBS, zname), model, preprocess)
        np.savez(out, shots=np.array(shots), vectors=vecs)
        print(f"[{k}/{len(zips)}] {v3c_id}: {len(shots)} shots")

    all_vecs, rows = [], []
    for zname in zips:
        v3c_id = zname[:-4]
        data = np.load(os.path.join(OUT_DIR, v3c_id + ".npz"))
        if len(data["shots"]) == 0:
            continue
        all_vecs.append(data["vectors"])
        rows += [(v3c_id, int(s)) for s in data["shots"]]
    np.save(f"clip_vectors{suffix}.npy", np.concatenate(all_vecs))
    with open(f"clip_shots{suffix}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["v3cId", "shot"])
        w.writerows(rows)
    print(f"Done: {len(rows)} shot vectors saved to clip_vectors{suffix}.npy and clip_shots{suffix}.csv")


if __name__ == "__main__":
    main()
