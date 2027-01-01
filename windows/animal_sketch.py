# Animal sketch classification, trained on Google's Quick, Draw! bitmap dataset.
# Dataset: https://github.com/googlecreativelab/quickdraw-dataset (CC BY 4.0).
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn

CLASSES = ("cat", "dog", "bird", "fish", "rabbit", "elephant", "horse", "sheep")
LABELS = ("猫", "狗", "鸟", "鱼", "兔子", "大象", "马", "绵羊")
MODEL_PATH = Path(__file__).resolve().parent / "animal_sketch.pth"


class SketchNet(nn.Module):
    def __init__(self, classes=len(CLASSES)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.Conv2d(48, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 80, 3, padding=1),
            nn.BatchNorm2d(80),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(80 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def prepare_image(image):
    """White strokes on black background -> centered 28x28 greyscale bitmap."""
    image = image.convert("L")
    box = image.point(lambda p: 255 if p >= 24 else 0).getbbox()
    if box is None:
        raise ValueError("请先画出动物轮廓")
    image = ImageOps.contain(image.crop(box), (24, 24), Image.Resampling.LANCZOS)
    result = Image.new("L", (28, 28))
    result.paste(image, ((28 - image.width) // 2, (28 - image.height) // 2))
    return result


@lru_cache(maxsize=1)
def load_sketch_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("animal_sketch.pth 不存在，请先训练手绘动物模型")
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    if tuple(checkpoint["classes"]) != CLASSES:
        raise ValueError("手绘动物模型类别顺序不匹配")
    model = SketchNet()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def predict_sketch(image):
    """Return (Chinese class name, model confidence from 0 to 1)."""
    bitmap = np.array(prepare_image(image), dtype=np.float32) / 255.0
    x = torch.from_numpy(bitmap).unsqueeze(0).unsqueeze(0)
    with torch.inference_mode():
        prob = load_sketch_model()(x).softmax(dim=1)[0]
        best = int(prob.argmax())
        return LABELS[best], float(prob[best])
