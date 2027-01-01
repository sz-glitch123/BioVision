"""Build the independent confirmation split, excluding all earlier species.

Usage: python prepare_confirm.py --model-dir path/to/species_eva02 [--download]
The second Parquet shard is the sampling frame. No network calls in evaluation.
Run this in a private scratch directory. Do not redistribute photos or attribution data.
"""
from pathlib import Path
import argparse
from collections import defaultdict, Counter
import hashlib
import random
import io
import json

from PIL import Image
import pyarrow.parquet as pq


REVISION = 'e282d011f111c7101f8c7b272174ba9502a60134'
SOURCE = 'https://huggingface.co/datasets/MVRL/iNat-2021-val/resolve/' + REVISION + '/data/train-00001-of-00017.parquet'
SHA256 = '553255646e9ecd305363a6f9c69df6ecbe553dc0c83960a7b9b3ee38c4da3a55'
SEED = 20270102
DEV = 0
TEST = 512


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def acquire(download):
    path = Path('source.parquet')
    if not path.exists() and download:
        import requests

        tmp = path.with_suffix('.parquet.part')
        with requests.get(SOURCE, stream=True, timeout=(15, 90)) as response:
            response.raise_for_status()
            with tmp.open('wb') as file:
                for data in response.iter_content(1024 * 1024):
                    file.write(data)
        if digest(tmp) != SHA256:
            raise ValueError('Parquet SHA-256 mismatch')
        tmp.rename(path)
    if digest(path) != SHA256:
        raise ValueError('Parquet SHA-256 mismatch')
    return pq.ParquetFile(path)


def apportion(sizes, count):
    # Hamilton largest-remainder allocation, proportional to unique species.
    total = sum(sizes.values())
    quotas = {g: size * count // total for g, size in sizes.items()}
    ranking = sorted(sizes, key=lambda g: (-((sizes[g] * count) % total), g))
    for group in ranking[:count - sum(quotas.values())]:
        quotas[group] += 1
    return quotas


def select(source, config):
    names = config['label_names']
    groups = {i for i, name in enumerate(names)
              if config['label_descriptions'][name].rsplit(', ', 1)[-1] == 'Plant'}
    assert len(groups) == 4271 and len(names) == 10000
    earlier = json.loads(Path('../manifest.json').read_text('utf-8'))['images']
    assert len(earlier) == 320
    banned = {x['class_id'] for x in earlier}
    strata = defaultdict(lambda: defaultdict(list))
    fields = ['id', 'file_name', 'category_id', 'license', 'rights_holder']
    for idx, row in enumerate(source.read(columns=fields).to_pylist()):
        taxonomy = row['file_name'].split('/')[-2].split('_')
        cid = int(row['category_id'])
        assert int(taxonomy[0]) == cid
        assert (cid in groups) == (taxonomy[1] == 'Plantae')
        if cid not in groups or cid in banned:
            continue
        sci = ' '.join(taxonomy[-2:])
        # Competition folder omits the hybrid symbol for the cultivated apple.
        if cid == 9399 and sci == "Malus domestica":
            sci = "Malus ×domestica"
        if sci != names[cid]:
            raise ValueError((cid, sci, names[cid]))
        group = taxonomy[3]
        strata[group][cid].append(dict(row_idx=idx, class_id=cid, scientific=sci, group=group,
                                       phylum=taxonomy[2], family=taxonomy[5], source_id=row['id'],
                                       source_path=row['file_name'], license_id=row['license'],
                                       rights_holder=row['rights_holder']))
    sizes = {g: len(classes) for g, classes in sorted(strata.items())}
    allocation = apportion(sizes, DEV + TEST)
    development = apportion(allocation, DEV)
    randomizer = random.Random(SEED)
    outputs = {}
    for group in sorted(strata):
        classes = strata[group]
        ids = randomizer.sample(sorted(classes), allocation[group])
        for i, cid in enumerate(ids):
            sample = randomizer.choice(classes[cid])
            split = 'dev' if i < development[group] else 'test'
            sample.update(split=split, file=f"images/{sample['row_idx']}_{cid}.jpg")
            outputs[sample['row_idx']] = sample
    assert len(outputs) == len(set(r['class_id'] for r in outputs.values())) == DEV + TEST
    assert Counter(r['split'] for r in outputs.values()) == Counter({'dev': DEV, 'test': TEST})
    return outputs, sizes


def extract(source, rows):
    Path('images').mkdir(exist_ok=True)
    idx = 0
    for batch in source.iter_batches(batch_size=64, columns=['id', 'image']):
        for r in batch.to_pylist():
            if idx in rows:
                meta = rows[idx]
                if r['id'] != meta['source_id']:
                    raise ValueError('Data stream misalignment')
                data = r['image']['bytes']
                with Image.open(io.BytesIO(data)) as image:
                    assert image.format == 'JPEG'
                    image.verify()
                Path(meta['file']).write_bytes(data)
                meta['sha256'] = hashlib.sha256(data).hexdigest()
            idx += 1
    assert len({r['sha256'] for r in rows.values()}) == len(rows)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--model-dir', type=Path, required=True)
    args.add_argument('--download', action='store_true')
    opts = args.parse_args()
    if Path('manifest.json').exists():
        raise FileExistsError('Keep the locked manifest. Use a fresh directory for a new sample.')
    cfg = json.loads((opts.model_dir / 'config.json').read_text('utf-8'))
    source = acquire(opts.download)
    rows, frame = select(source, cfg)
    print('Sampling frame', frame, flush=True)
    extract(source, rows)
    earlier = json.loads(Path('../manifest.json').read_text('utf-8'))['images']
    for key in ('class_id', 'source_id', 'sha256', 'scientific'):
        assert {x[key] for x in earlier}.isdisjoint({x[key] for x in rows.values()})
    manifest = dict(source=SOURCE, source_sha256=SHA256, split='iNat21 validation (mirror split train)',
                    seed=SEED, frame_unique_species=frame, dev=DEV, test=TEST,
                    rule='Independent confirmation only, 512 previously unseen species from the second shard, exclude all 320 species in the first study.',
                    images=[rows[i] for i in sorted(rows)])
    out = Path('manifest.json')
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), 'utf-8')
    print('Manifest', digest(out), len(rows), flush=True)


if __name__ == '__main__':
    main()
