"""Fine-tune and evaluate Sparse4D on sequential BEV frames."""
import argparse
import json
import math
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch

from ..detection_metrics import score_records, summary
from ..geometry import grid_annotations, write_json
from . import CLASSES, WEIGHTS
from .data import Frames, decode, targets
from .loss import detection_loss
from .model import Sparse4D, Stream


def identity(item):
    return item


def load(version, path, device, history=None):
    # Accept only tensor checkpoints and primitive metadata. No partial state loading.
    raw = torch.load(path, map_location='cpu', weights_only=True)
    info = raw.get('meta', {})
    if 'version' in info and info['version'] != version:
        raise ValueError(f'Wrong Sparse4D version for {path}')
    if 'classes' in info and tuple(info['classes']) != CLASSES:
        raise ValueError(f'Unexpected checkpoint classes for {path}')
    model = Sparse4D(version, history if history is not None else info.get('history_len'))
    model.load_state_dict(raw.get('state_dict', raw), strict=True)
    return model.to(device).eval()


def loader(ds, workers):
    return torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=workers,
                                       collate_fn=identity)


@torch.no_grad()
def validate(model, ds, args, dest, score=True):
    model.eval()
    stream = Stream()
    predictions = []
    for images, projection, meta in loader(ds, args.workers):
        out = model(images.to(args.device), projection.to(args.device), meta, stream)
        predictions.append(decode(out, meta))
    write_json(dest / 'predictions.json', predictions)
    if not score:
        return
    truth = [dict(scene=f.get('scene'), timestamp=f['timestamp'], objects=grid_annotations(ds.root, f))
             for f in ds.frames]
    report = score_records(truth, predictions, CLASSES, [-51.2, -51.2, -5., 51.2, 51.2, 5.])
    report['protocol'].update(coordinates=ds.grid, temporal_frames=stream.temporal_frames)
    write_json(dest / 'nuscenes_metrics.json', report)
    metrics = dict(summary(report), frames=len(ds), temporal=stream.temporal_frames,
                   included=report['protocol']['classes'])
    print(dest.name, json.dumps(metrics), flush=True)
    if metrics['mAP'] is None:
        raise ValueError('No ground truth in evaluation region')
    return metrics


def train_epoch(model, ds, args, opt, epoch, parameters):
    stream = Stream()
    model.tune(args.scope)
    opt.zero_grad(set_to_none=True)
    updates, totals, started = 0, {}, time.time()
    steps = math.ceil(len(ds) / args.accumulate)
    for i, (img, projection, meta) in enumerate(loader(ds, args.workers)):
        boxes, labels = targets(ds.root, ds.frames[i])
        out = model(img.to(args.device), projection.to(args.device), meta, stream)
        loss = detection_loss(out, torch.as_tensor(boxes, device=args.device),
                              torch.as_tensor(labels, device=args.device))
        group_start = (i // args.accumulate) * args.accumulate
        group_len = min(args.accumulate, len(ds) - group_start)
        (sum(loss.values()) / group_len).backward()
        for key, value in loss.items():
            totals[key] = totals.get(key, 0.) + value.detach()
        if i + 1 == group_start + group_len:
            torch.nn.utils.clip_grad_norm_(parameters, 5., error_if_nonfinite=True)
            step = (epoch - 1) * steps + updates
            ratio = .55 + .45 * math.cos(math.pi * step / (steps * args.epochs))
            opt.param_groups[0]['lr'] = args.lr * ratio
            opt.step()
            opt.zero_grad(set_to_none=True)
            updates += 1
        if (i + 1) % 50 == 0 or i + 1 == len(ds):
            print(f'epoch={epoch} frame={i+1}/{len(ds)} updates={updates} '
                  f'loss={float(sum(totals.values()))/(i+1):.5f} seconds={time.time()-started:.1f}',
                  flush=True)
    return dict(frames=len(ds), updates=updates, temporal=stream.temporal_frames,
                losses={k: float(v)/len(ds) for k, v in totals.items()})


def save_checkpoint(model, path, epoch, metrics):
    tmp = path.with_suffix('.tmp')
    torch.save(dict(state_dict=model.state_dict(), meta=dict(version=model.version,
                    history_len=model.history_len, epoch=epoch, classes=CLASSES, metrics=metrics)), tmp)
    tmp.replace(path)


def run(args):
    cv2.setNumThreads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    filename = WEIGHTS[args.version]
    source = args.weights_dir or Path('checkpoints')
    if not args.weights_dir and not (source / filename).is_file():
        source = Path('../TRT_FlashOcc/checkpoints')
    checkpoint = args.checkpoint or source / filename
    print(args.version, args.action, checkpoint, flush=True)
    model = load(args.version, checkpoint, args.device, args.history)
    name = 'v1_h1' if model.history_len == 1 else args.version
    root = args.work_dir or Path('work_dirs/sparse4d') / name / args.action
    if args.action == 'train' and root.exists() and any(root.iterdir()):
        raise FileExistsError(f'Please specify a new --work-dir, {root} already contains files')
    val = Frames(args.data, args.split, args.version, args.limit)
    if args.action == 'export':
        from .deploy import export
        return export(model, val, args, root)
    if args.action != 'train':
        return validate(model, val, args, root, args.action == 'eval')
    train = Frames(args.data, 'train', args.version, args.limit)
    if train.grid != val.grid:
        raise ValueError('Training and validation grids differ')
    params = model.tune(args.scope)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=.01)
    metadata = dict(version=args.version, history_len=model.history_len, data=str(args.data), initial=checkpoint.name,
                    grid=train.grid, scope=args.scope, epochs=args.epochs, lr=args.lr,
                    accumulate=args.accumulate, seed=args.seed, limit=args.limit,
                    trainable=sum(p.numel() for p in params), total=sum(p.numel() for p in model.parameters()),
                    train_frames=len(train), val_frames=len(val), history=[])
    print(metadata, flush=True)
    write_json(root / 'run.json', metadata)
    metadata['baseline'] = validate(model, val, args, root / 'baseline')
    write_json(root / 'run.json', metadata)
    best = -1
    for epoch in range(1, args.epochs + 1):
        stats = train_epoch(model, train, args, opt, epoch, params)
        result = validate(model, val, args, root / f'epoch_{epoch}')
        save_checkpoint(model, root / 'latest.pth', epoch, result)
        if result['mAP'] > best:
            best = result['mAP']
            metadata['best_epoch'] = epoch
            save_checkpoint(model, root / 'best.pth', epoch, result)
        metadata['history'].append(dict(epoch=epoch, train=stats, val=result))
        write_json(root / 'run.json', metadata)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('train', 'eval', 'predict', 'export'))
    p.add_argument('--version', choices=WEIGHTS, default='v3')
    p.add_argument('--history', choices=(1, 4), type=int, help='v1 only, defaults to H4 or checkpoint')
    p.add_argument('--data', type=Path, default=Path('data/mini_full_ego'))
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--weights-dir', type=Path, help='Initial weights, local checkpoints or sibling TRT_FlashOcc/checkpoints')
    p.add_argument('--work-dir', type=Path)
    p.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--scope', choices=('refine', 'tail', 'block'), default='tail')
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--accumulate', type=int, default=4)
    p.add_argument('--device', default='cuda')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, default=0, help='First N frames per split for smoke tests')
    p.add_argument('--exporter', type=Path, help='Trusted path to export_sparse4d_onnx.py')
    p.add_argument('--sparse-repo', type=Path, help='Trusted SparseEnd2End checkout')
    args = p.parse_args()
    if args.history is not None and args.version != 'v1':
        p.error('--history is for Sparse4D v1 only')
    if args.action == 'export' and not (args.exporter and (args.version == 'v1' or args.sparse_repo)):
        p.error('export requires --exporter and, for v2/v3, --sparse-repo')
    if args.action == 'train' and args.split != 'val':
        p.error('Training requires --split val')
    if min(args.epochs, args.accumulate) < 1 or args.workers < 0 or args.limit < 0 or not 0 < args.lr < 1:
        p.error('Invalid epochs, accumulation, workers, limit or learning rate')
    run(args)


if __name__ == '__main__':
    main()
