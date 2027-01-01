"""Evaluate the EVA-02 baseline with a held-out, class-disjoint selection rule.
Run in the sample directory with --windows pointing to the Windows Python source.
All data must already be present. Network access is disabled by an audit hook.
"""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import sys
import os
import time

from PIL import Image
import torch


def disable_network(event, args):
    if event in {'socket.connect', 'socket.getaddrinfo', 'socket.sendto'}:
        raise RuntimeError('Network disabled during evaluation')


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def save(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), 'utf-8')


def statistics(rows, choice):
    def report(group):
        n = len(group)
        pred = [r[choice] for r in group]
        top1 = sum(q['rank'] == 1 for q in pred)
        top5 = sum(q['rank'] is not None for q in pred)
        rejected = sum(q['confidence'] < 0.35 or not q['plant'] for q in pred)
        accepted_hits = sum(q['rank'] == 1 and q['confidence'] >= 0.35 for q in pred)
        return dict(n=n, top1_hits=top1, top5_hits=top5, top1=top1/n, top5=top5/n,
                    nonplant_top1=sum(not q['plant'] for q in pred),
                    confidence_below_035=sum(q['confidence'] < .35 for q in pred),
                    confidence_below_015=sum(q['confidence'] < .15 for q in pred),
                    rejected_or_uncertain=rejected, accepted_hits=accepted_hits,
                    strict_accuracy=accepted_hits/n,
                    accepted_precision=accepted_hits/(n-rejected) if n != rejected else None)
    out = report(rows)
    out['strata'] = {g: report([r for r in rows if r['group'] == g])
                     for g in sorted(set(r['group'] for r in rows))}
    return out


def evaluate(model, records, size):
    names = model.categories()
    results = []
    for start in range(0, len(records), size):
        chunk = records[start:start + size]
        images = []
        for row in chunk:
            src = Path(row['file'])
            if digest(src) != row['sha256']:
                raise ValueError('Local image hash mismatch')
            if (names[row['class_id']]['scientific'] != row['scientific']
                    or names[row['class_id']]['group'] != 'Plant'):
                raise ValueError('Model and data labels differ')
            with Image.open(src) as image:
                images.append(image.convert('RGB'))
        original, average = model.predict_batch_variants(images, mirror=True)
        for row, x, y in zip(chunk, original, average, strict=True):
            item = {k: row[k] for k in ('class_id', 'scientific', 'file', 'split', 'group')}
            for kind, p in [('original', x), ('mirror_mean', y)]:
                assert len(p) == 10000 and torch.isfinite(p).all()
                values, indices = torch.topk(p, k=5)
                ids = indices.tolist()
                rank = ids.index(row['class_id']) + 1 if row['class_id'] in ids else None
                item[kind] = dict(rank=rank, top5_ids=ids, confidence=float(values[0]),
                                  plant=names[ids[0]]['group'] == 'Plant')
            results.append(item)
        if len(results) % 32 == 0:
            print('Scored', records[0]['split'], len(results), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows', type=Path, required=True)
    parser.add_argument('--batch', type=int, choices=[1, 2, 3, 4], default=4)
    parser.add_argument('--output', type=Path, default=Path('metrics'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.addaudithook(disable_network)
    sys.path.insert(0, str(args.windows.resolve()))
    import animal_species as model

    torch.set_num_threads(4)
    if torch.cuda.is_available():
        total_gpu = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, (4 * 1024**3) / total_gpu), 0)
        torch.cuda.reset_peak_memory_stats()
    manifest = Path('manifest.json')
    metadata = json.loads(manifest.read_text('utf-8'))
    rows = metadata['images']
    assert len({r['class_id'] for r in rows}) == len({r['sha256'] for r in rows}) == 320
    assert Counter(r['split'] for r in rows) == {'dev': 64, 'test': 256}
    weights = digest(model.WEIGHTS)
    if weights != '94eda60d0f0fdb5b8d497bd897c1927a3d5fb80a783c77726414926d330656be':
        raise ValueError('Unexpected EVA-02 checkpoint')
    start = time.monotonic()
    dev = evaluate(model, [r for r in rows if r['split'] == 'dev'], args.batch)
    options = ('original', 'mirror_mean')
    dev_summary = {k: statistics(dev, k) for k in options}
    choice = max(options, key=lambda k: dev_summary[k]['top1_hits'])
    lock = dict(manifest_sha256=digest(manifest), weight_sha256=weights,
                seed=metadata['seed'], rule=metadata['rule'], selected=choice, dev=dev_summary)
    lock_file = args.output / 'selection.json'
    if lock_file.exists() and json.loads(lock_file.read_text('utf-8')) != lock:
        raise ValueError('Existing selection lock differs')
    save(lock_file, lock)
    print('DEV LOCKED', choice,
          [(k, dev_summary[k]['top1_hits'], dev_summary[k]['top5_hits']) for k in options],
          flush=True)
    heldout = evaluate(model, [r for r in rows if r['split'] == 'test'], args.batch)
    result = dict(lock, test={k: statistics(heldout, k) for k in options},
                  inference_seconds=time.monotonic() - start, batch_size=args.batch,
                  device=str(model.load_species_model()[2]), torch_version=str(torch.__version__))
    if torch.cuda.is_available():
        result.update(gpu_name=torch.cuda.get_device_name(0),
                      gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved())
    save(args.output / 'metrics.json', result)
    save(args.output / 'predictions.json', dev + heldout)
    print('TEST', json.dumps(result['test'][choice]), flush=True)
    print('RESOURCE', {k:v for k,v in result.items() if k in
                       ['inference_seconds','gpu_name','gpu_peak_allocated_bytes',
                        'gpu_peak_reserved_bytes','device']}, flush=True)


if __name__ == '__main__':
    main()
