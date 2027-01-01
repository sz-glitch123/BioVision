"""Multiscale selection on the original dev split and a second independent confirmation."""
import argparse
from collections import Counter
from pathlib import Path
import os
import sys
import math
import time
import json
from PIL import Image
import torch
from evaluate_plants import digest, statistics, save, disable_network

CHOICES = {'original': (), 'full': ('full',), 'zoom': ('zoom',), 'both': ('full', 'zoom')}


def assess(folder, records, choices, model, views):
    cats = model.categories()
    started = time.monotonic()
    result = []
    for i in range(0, len(records), 4):
        block = records[i:i+4]
        images = []
        for r in block:
            path = folder / r['file']
            assert digest(path) == r['sha256']
            entry = cats[r['class_id']]
            assert entry['group'] == 'Plant' and entry['scientific'] == r['scientific']
            with Image.open(path) as im:
                images.append(im.convert('RGB'))
        native = model.predict_batch(images)
        scores = {key: views.combine_views(images, native, extra) for key, extra in choices.items()}
        for j, row in enumerate(block):
            item = {k: row[k] for k in ('file','split','scientific','class_id','group')}
            target = item['class_id']
            for kind, probs in scores.items():
                p = probs[j]
                assert len(p) == 10000 and torch.isfinite(p).all()
                v, inds = p.topk(5)
                ids = inds.tolist()
                item[kind] = dict(rank=ids.index(target)+1 if target in ids else None,
                                  top5_ids=ids, confidence=float(v[0]),
                                  plant=cats[ids[0]]['group']=='Plant',
                                  loss=-math.log(max(float(p[target]),1e-20)))
            result.append(item)
        if len(result) % 64 == 0:
            print('Scored',folder,len(result), 'in',round(time.monotonic()-started,2),flush=True)
    summary = {}
    for key in choices:
        report = statistics(result, key)
        report['nll'] = sum(x[key]['loss'] for x in result)/len(result)
        summary[key] = report
        print(key,report['top1_hits'],report['top5_hits'],round(report['nll'],6), flush=True)
    return result,summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows', required=True, type=Path)
    parser.add_argument('--confirm',action='store_true')
    args=parser.parse_args()
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    sys.addaudithook(disable_network)
    sys.path.insert(0,str(args.windows.resolve()))
    import animal_species as model
    import plant_views as views
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0,4*1024**3/total))
        torch.cuda.reset_peak_memory_stats()
    previous = json.loads(Path('metrics/selection.json').read_text('utf8'))
    assert previous['weight_sha256'] == digest(model.WEIGHTS)
    assert previous['manifest_sha256'] == digest(Path('manifest.json'))
    frame = json.loads(Path('manifest.json').read_text('utf8'))['images']
    keyfile = Path('metrics/strategy.json')
    if not args.confirm:
        rows = [x for x in frame if x['split']=='dev']
        assert len(rows)==64
        output,metrics = assess(Path('.'),rows,CHOICES,model,views)
        key = max(CHOICES,key=lambda k: (metrics[k]['top1_hits'],metrics[k]['top5_hits'],
                                         -metrics[k]['nll'],-len(CHOICES[k])))
        data = dict(dev=metrics,selected=key,views=CHOICES[key],threshold=views.TRIGGER,
                    protocol_sha256=digest(Path('protocol.txt')),
                    prep_sha256=digest(Path('confirm/prepare_confirm.py')))
        if keyfile.exists():
            raise FileExistsError('Do not revise the selection lock.')
        save(keyfile,data)
        save(Path('metrics/multidev.json'),output)
        print('LOCKED STRATEGY',key,flush=True)
    else:
        lock = json.loads(keyfile.read_text('utf8'))
        key = lock['selected']
        assert digest(Path('protocol.txt'))==lock['protocol_sha256']
        assert digest(Path('confirm/prepare_confirm.py'))==lock['prep_sha256']
        assert views.TRIGGER==lock['threshold']
        folder = Path('confirm')
        docs = json.loads((folder/'manifest.json').read_text('utf8'))
        rows = docs['images']
        assert len(rows)==512==len(set(r['class_id'] for r in rows))
        for field in ['class_id','scientific','source_id','sha256']:
            assert not ({r[field] for r in frame}&{r[field] for r in rows})
        output,metrics=assess(folder,rows,{'original':(),key:tuple(lock['views'])},model,views)
        result=dict(selected=key, test=metrics, manifest_sha256=digest(folder/'manifest.json'),
                    strategy_sha256=digest(keyfile), device=str(model.load_species_model()[2]))
        if torch.cuda.is_available():
            result.update(gpu_name=torch.cuda.get_device_name(0),
                          gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved())
        save(folder/'predictions.json',output)
        save(folder/'metrics.json',result)
        print('CONFIRM',key,metrics[key]['top1'],metrics[key]['top5'],flush=True)


if __name__ == '__main__':
    main()
