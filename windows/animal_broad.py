"""Local BioCLIP 2 image encoder + separate animal and plant taxonomy indexes. No network calls."""

from pathlib import Path
import json
from functools import lru_cache
import torch
from torch import nn
from PIL import ImageOps
from plant_names import chinese_name
import numpy as np
from torchvision.transforms import (
    Compose,
    Resize,
    CenterCrop,
    ToTensor,
    Normalize,
    InterpolationMode,
)
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "species_broad"
TRANSFORM = Compose(
    [
        Resize(224, interpolation=InterpolationMode.BICUBIC),
        CenterCrop(224),
        ToTensor(),
        Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),
    ]
)


def _path(kind, suffix):
    if kind not in ("animal", "plant"):
        raise ValueError("Unknown taxonomy")
    return DATA / f"{kind}_{suffix}"


@lru_cache(maxsize=2)
def labels(kind="animal"):
    return json.loads(_path(kind, "taxonomy.json").read_text("utf-8"))


@lru_cache(maxsize=1)
def _model():
    from open_clip.transformer import VisionTransformer

    m = VisionTransformer(
        image_size=224, patch_size=14, width=1024, layers=24, heads=16, mlp_ratio=4, output_dim=768
    )
    m.load_state_dict(load_file(str(DATA / "visual.safetensors"), device="cpu"), strict=True)
    m.eval()
    gpu = torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2200 * 1024**2
    if gpu:
        m = m.to(device="cuda", dtype=torch.float16)
    return m, torch.device("cuda" if gpu else "cpu")


def encode(images, batch_size=4):
    m, device = _model()
    outs = []
    for i in range(0, len(images), batch_size):
        x = torch.stack(
            [
                TRANSFORM(ImageOps.exif_transpose(p).convert("RGB"))
                for p in images[i : i + batch_size]
            ]
        )
        with torch.inference_mode():
            x = x.to(device, dtype=next(m.parameters()).dtype)
            try:
                z = m(x)
            except torch.cuda.OutOfMemoryError:
                # Explicit failover prevents using any more device memory.
                _model.cache_clear()
                m = m.float().cpu()
                torch.cuda.empty_cache()
                device = torch.device("cpu")
                z = m(x.float().cpu())
            z = nn.functional.normalize(z.float(), dim=-1).cpu()
        outs.append(z)
    return torch.cat(outs)


@lru_cache(maxsize=2)
def _index(kind="animal"):
    return np.load(_path(kind, "embeddings.npy"), mmap_mode="r", allow_pickle=False)


def score(features, topk=5, kind="animal"):
    """Cosine similarities; not calibrated species probabilities."""
    device = torch.device(
        "cuda"
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 1300 * 1024**2
        else "cpu"
    )
    vecs = features.to(device)
    bestv = torch.empty((len(features), 0), device=device)
    besti = torch.empty((len(features), 0), device=device, dtype=torch.long)
    mat = _index(kind)
    for j in range(0, len(mat), 16384):
        c = torch.tensor(np.array(mat[j : j + 16384], dtype=np.float32), device=device)
        vals, inds = (vecs @ c.T).topk(min(topk, len(c)), dim=1)
        v = torch.cat([bestv, vals], 1)
        ind = torch.cat([besti, inds + j], 1)
        bestv, ix = v.topk(min(topk, v.shape[1]), dim=1)
        besti = torch.gather(ind, 1, ix)
        del c, v, ind, vals, inds, ix
    return besti.cpu(), bestv.cpu()


def candidates(image, topk=5, kind="animal"):
    rows = labels(kind)
    if len(rows) != len(_index(kind)):
        raise ValueError("候选名称与向量数量不符")
    idx, val = score(encode([image]), topk, kind)
    return [(rows[int(j)], float(v)) for j, v in zip(idx[0], val[0])]


def release():
    _model.cache_clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def count():
    return len(labels())


# UI-facing APIs. Scores shown for broad search are raw cosine similarities,
# not probabilities. The optional supplemental head is used in fine mode only.
def broad_count(kind="animal"):
    # The matrix shape is available without parsing hundreds of thousands of names.
    return len(_index(kind))


@lru_cache(maxsize=1)
def ambiguous_names():
    path = ROOT / "ambiguous_names.json"
    return set(json.loads(path.read_text("utf-8"))) if path.is_file() else set()


def format_candidate(entry, kind="animal"):
    scientific, common = entry[:2]
    if scientific.casefold() in ambiguous_names():
        common = ""
    preferred = {
        "Turritopsis dohrnii": "灯塔水母",
        "Paralichthys olivaceus": "牙鲆",
        "Pleuronectes platessa": "欧洲鲽",
        "Hippoglossus hippoglossus": "大西洋庸鲽",
        "Solea solea": "欧洲舌鳎",
        "Scophthalmus maximus": "大菱鲆",
        "Crocodylus niloticus": "尼罗鳄",
    }
    name = (chinese_name(scientific) or common) if kind == "plant" else preferred.get(scientific, common)
    return f"{name}（{scientific}）" if name and name != scientific else scientific


def predict_broad(image, kind="animal"):
    res = candidates(image, 3, kind)
    text = "\n".join(f"{i + 1}. {format_candidate(entry, kind)}" for i, (entry, s) in enumerate(res))
    return text, res[0][1]


@lru_cache(maxsize=1)
def _extra():
    meta = json.loads((DATA / "extra_ensemble.json").read_text("utf-8"))
    weights = load_file(str(DATA / "extra_ensemble.safetensors"), device="cpu")
    heads = []
    for j in meta["selected_heads"]:
        kind = meta["heads"][j]["type"]
        if kind == "linear":
            head = nn.Module()
            head.fc = nn.Linear(768, len(meta["names"]) + 1)
            scale = 10
        else:
            head = nn.Module()
            head.net = nn.Sequential(
                nn.Linear(768, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(512, len(meta["names"]) + 1),
            )
            scale = 1
        prefix = f"head{j}."
        head.load_state_dict(
            {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}, strict=True
        )
        head.eval()
        heads.append((head, scale, kind))
    return heads, meta


def has_extension():
    return all(
        (DATA / name).is_file()
        for name in ("visual.safetensors", "extra_ensemble.json", "extra_ensemble.safetensors")
    )


def extra_names():
    if not has_extension():
        return []
    # Only taxonomic names, no large model dependencies when painting a menu.
    return json.loads((DATA / "extra_ensemble.json").read_text("utf-8"))["names"]


def extra_probs(features):
    heads, meta = _extra()
    with torch.inference_mode():
        pro = []
        for h, s, kind in heads:
            logits = (h.fc(features) if kind == "linear" else h.net(features)) * s
            pro.append(logits.softmax(1))
        return torch.stack(pro).mean(0), meta


def predict_extra_batch(images, batch_size=4):
    p, meta = extra_probs(encode(images, batch_size))
    conf, idx = p.max(1)
    out = []
    for i, c in zip(idx.tolist(), conf.tolist()):
        if i == len(meta["names"]) or c < meta["threshold"]:
            out.append((None, float(c), None))
        else:
            sci = meta["names"][i]
            common = meta["common"][i]
            out.append((format_candidate([sci, common]), float(c), sci))
    return out


def predict_extra(image):
    label, conf, _ = predict_extra_batch([image], 1)[0]
    return label, conf
