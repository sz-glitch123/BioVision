"""Plant classification on original EVA-02 classes, sharing the loaded network."""

from PIL import Image, ImageOps
import torch

import animal_species

# The first (standard) view is always included. The other views are only used
# below the fixed trigger confidence. Do not re-normalize softmax over plants.
EXTRA_VIEWS = ("full", "zoom")
TRIGGER = 0.90


def _view(image, kind):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    if kind == "full":
        return rgb.resize((336, 336), Image.Resampling.BICUBIC)
    if kind == "zoom":
        edge = round(min(rgb.size) * 0.85)
        x = (rgb.width - edge) // 2
        y = (rgb.height - edge) // 2
        return rgb.crop((x, y, x + edge, y + edge))
    raise ValueError(f"Unknown plant view {kind!r}")


def combine_views(images, original, views):
    if not views:
        return original
    extra = (original.max(1).values < TRIGGER).nonzero().flatten().tolist()
    if not extra:
        return original
    result = original.clone()
    for kind in views:
        crops = [_view(images[i], kind) for i in extra]
        result[extra] += animal_species.predict_batch(crops)
    result[extra] /= 1 + len(views)
    return result


def predict_plants(images):
    """Return CPU probabilities of shape (n, 10000) in EVA-02 model order."""
    if not images:
        return torch.empty((0, 10000))
    batches = []
    for start in range(0, len(images), 4):
        block = images[start:start + 4]
        batches.append(combine_views(block, animal_species.predict_batch(block), EXTRA_VIEWS))
    return torch.cat(batches)
