"""离线精细动植物识别。EVA-02 在 iNaturalist 2021 上训练。
模型来源：https://huggingface.co/timm/eva02_large_patch14_clip_336.merged2b_ft_inat21
发布方模型卡：Top-1 92.05%，Top-5 98.01%（官方 iNat21 验证集）。
模型权重许可 CC BY-NC 4.0，仅用于非商业学习/研究。
"""

from pathlib import Path
import json
from functools import lru_cache
import torch
from PIL import Image, ImageOps
from plant_names import chinese_name

ROOT = Path(__file__).resolve().parent / "species_eva02"
CONFIG = ROOT / "config.json"
WEIGHTS = ROOT / "model.safetensors"
ANIMAL_GROUPS = {
    "Animal": "其他动物",
    "Arachnid": "蛛形类",
    "Insect": "昆虫",
    "Ray-finned fish": "辐鳍鱼类",
    "Amphibian": "两栖类",
    "Bird": "鸟类",
    "Mammal": "哺乳类",
    "Reptile": "爬行类",
    "Mollusk": "软体动物",
}
# Verified scientific names only. Rare names retain the model's actual English
# common name and Latin binomial rather than inventing Chinese translations.
CHINESE = {
    "Felis catus": "家猫",
    "Canis lupus": "灰狼",
    "Canis lupus familiaris": "家犬",
    "Canis familiaris": "家犬",
    "Canis latrans": "郊狼",
    "Vulpes vulpes": "赤狐",
    "Ursus americanus": "美洲黑熊",
    "Ursus arctos": "棕熊",
    "Panthera leo": "狮子",
    "Panthera tigris": "老虎",
    "Panthera pardus": "花豹",
    "Lynx rufus": "短尾猫",
    "Puma concolor": "美洲狮",
    "Haliaeetus leucocephalus": "白头海雕",
    "Aquila chrysaetos": "金雕",
    "Passer domesticus": "家麻雀",
    "Passer montanus": "树麻雀",
    "Columba livia": "原鸽",
    "Pica pica": "喜鹊",
    "Corvus corax": "渡鸦",
    "Anas platyrhynchos": "绿头鸭",
    "Cygnus olor": "疣鼻天鹅",
    "Cygnus atratus": "黑天鹅",
    "Branta canadensis": "加拿大雁",
    "Grus japonensis": "丹顶鹤",
    "Ardea cinerea": "苍鹭",
    "Pavo cristatus": "蓝孔雀",
    "Gallus gallus": "原鸡",
    "Ara ararauna": "蓝黄金刚鹦鹉",
    "Melopsittacus undulatus": "虎皮鹦鹉",
    "Ailurus fulgens": "小熊猫",
    "Ailuropoda melanoleuca": "大熊猫",
    "Elephas maximus": "亚洲象",
    "Loxodonta africana": "非洲草原象",
    "Oryctolagus cuniculus": "穴兔",
    "Sciurus carolinensis": "灰松鼠",
    "Sus scrofa": "野猪",
    "Bos taurus": "牛",
    "Equus caballus": "马",
    "Odocoileus virginianus": "白尾鹿",
    "Cervus elaphus": "马鹿",
    "Rattus norvegicus": "褐家鼠",
    "Mus musculus": "小家鼠",
    "Apis mellifera": "西方蜜蜂",
    "Danaus plexippus": "帝王蝶",
    "Papilio machaon": "金凤蝶",
    "Pieris rapae": "菜粉蝶",
    "Harmonia axyridis": "异色瓢虫",
    "Coccinella septempunctata": "七星瓢虫",
    "Musca domestica": "家蝇",
    "Culex pipiens": "骚扰库蚊",
    "Lumbricus terrestris": "普通蚯蚓",
    "Trachemys scripta": "彩龟",
    "Chelonia mydas": "绿海龟",
    "Iguana iguana": "绿鬣蜥",
    "Crocodylus niloticus": "尼罗鳄",
    "Alligator mississippiensis": "美洲短吻鳄",
    "Naja naja": "印度眼镜蛇",
    "Python regius": "球蟒",
    "Rana temporaria": "欧洲林蛙",
    "Lithobates catesbeianus": "牛蛙",
    "Carassius auratus": "金鱼",
    "Cyprinus carpio": "鲤鱼",
    "Octopus vulgaris": "普通章鱼",
    "Tursiops truncatus": "宽吻海豚",
    "Megaptera novaeangliae": "座头鲸",
    "Orcinus orca": "虎鲸",
    "Phoca vitulina": "港海豹",
    "Phascolarctos cinereus": "考拉",
}


@lru_cache(maxsize=1)
def read_config():
    cfg = json.loads(CONFIG.read_text("utf-8"))
    assert cfg["architecture"] == "eva02_large_patch14_clip_336"
    assert len(cfg["label_names"]) == cfg["num_classes"] == 10000
    return cfg


@lru_cache(maxsize=1)
def categories():
    cfg = read_config()
    result = []
    for index, scientific in enumerate(cfg["label_names"]):
        common, group = cfg["label_descriptions"][scientific].rsplit(", ", 1)
        result.append(
            {
                "index": index,
                "scientific": scientific,
                "common": common,
                "group": group,
                "chinese": (chinese_name(scientific) if group == "Plant" else CHINESE.get(scientific, "")),
            }
        )
    return result


def original_animal_count():
    return sum(x["group"] in ANIMAL_GROUPS for x in categories())


def animal_count():
    from animal_broad import extra_names

    return len(
        {x["scientific"] for x in categories() if x["group"] in ANIMAL_GROUPS} | set(extra_names())
    )


@lru_cache(maxsize=1)
def load_species_model():
    # Local safetensors prepared by prepare_assets.py. No pretrained online calls.
    if not CONFIG.is_file() or not WEIGHTS.is_file():
        raise FileNotFoundError("缺少物种识别模型，请确认 species_eva02 文件夹完整")
    import timm
    from safetensors.torch import load_file
    from timm.data import create_transform

    cfg = read_config()
    data_cfg = cfg["pretrained_cfg"]
    model = timm.create_model(
        cfg["architecture"],
        pretrained=False,
        num_classes=cfg["num_classes"],
        global_pool=cfg["global_pool"],
    )
    model.load_state_dict(load_file(str(WEIGHTS), device="cpu"), strict=True)
    model.eval()
    device = torch.device(
        "cuda"
        if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2300 * 1024**2
        else "cpu"
    )
    model = model.to(device)
    transform = create_transform(
        input_size=tuple(data_cfg["input_size"]),
        mean=tuple(data_cfg["mean"]),
        std=tuple(data_cfg["std"]),
        interpolation=data_cfg["interpolation"],
        crop_pct=data_cfg["crop_pct"],
        crop_mode=data_cfg.get("crop_mode", "center"),
        is_training=False,
    )
    return model, transform, device


def predict_batch_variants(images, mirror=True):
    """Evaluate the original view plus a horizontal mirror, with no training."""
    model, transform, device = load_species_model()
    batch = torch.stack(
        [transform(ImageOps.exif_transpose(im).convert("RGB")) for im in images]
    ).to(device)

    def forward(x):
        with torch.inference_mode():
            if device.type == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                with torch.autocast(device_type="cuda", dtype=dtype):
                    logits = model(x)
            else:
                logits = model(x)
        return logits.float().softmax(dim=1).cpu()

    standard = forward(batch)
    if not mirror:
        return standard, standard
    mirrored = forward(torch.flip(batch, dims=[3]))
    return standard, (standard + mirrored) / 2.0


def predict_batch(images):
    return predict_batch_variants(images, mirror=False)[0]


def display_label(entry):
    scientific = entry["scientific"]
    common = entry["chinese"] or entry["common"]
    return common if common == scientific else common + "（" + scientific + "）"


def predict_legacy_species(image: Image.Image) -> tuple[str, float]:
    prob = predict_batch([image])[0]
    index = int(prob.argmax())
    entry = categories()[index]
    confidence = float(prob[index])
    if entry["group"] not in ANIMAL_GROUPS:
        return "暂未可靠识别到动物物种", confidence
    if confidence < 0.15:
        return "物种不确定：" + display_label(entry), confidence
    return display_label(entry), confidence


def predict_species(image: Image.Image) -> tuple[str, float]:
    """First recognize the trained extension classes, then defer to original EVA."""
    from animal_broad import has_extension, predict_extra

    if has_extension():
        label, confidence = predict_extra(image)
        if label is not None:
            return label, confidence
    return predict_legacy_species(image)

# Both fine modes share a single 10,000-way model. Never run the animal
# extension on a plant query or renormalize scores across just one kingdom.

@lru_cache(maxsize=1)
def plant_categories():
    plants = tuple(entry for entry in categories() if entry["group"] == "Plant")
    if len({x["scientific"] for x in plants}) != 4271 or len(plants) != 4271:
        raise ValueError("植物标签与 iNat21 模型不匹配")
    return plants


def plant_count():
    return len(plant_categories())


def classify_plant(probabilities):
    prob = probabilities.flatten()
    if prob.numel() != len(categories()) or not torch.isfinite(prob).all():
        raise ValueError("无效的植物模型输出")
    index = int(prob.argmax())
    entry = categories()[index]
    if entry["group"] != "Plant":
        return "暂未可靠识别到植物物种", 0.0
    return display_label(entry), float(prob[index])


def predict_plant(image: Image.Image) -> tuple[str, float]:
    plant_categories()
    from plant_views import predict_plants

    probabilities = predict_plants([image])[0]
    return classify_plant(probabilities)
