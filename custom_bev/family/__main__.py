"""Command line for the six-view, checkpoint-compatible networks."""
import argparse
import json
import os
from pathlib import Path

from .profiles import ALIASES, PROFILES, get

DEFAULT_SDK = Path(__file__).resolve().parents[3] / 'TRT_FlashOcc'


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return value


def options():
    parser = argparse.ArgumentParser(prog='bash run.sh family')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('list', 'train', 'eval', 'predict', 'export', 'build', 'convert'):
        cmd = commands.add_parser(name)
        cmd.add_argument('--sdk', type=Path, default=os.getenv('FLASHOCC_SDK', DEFAULT_SDK))
        if name == 'list':
            continue
        cmd.add_argument('model', choices=sorted(set(PROFILES) | set(ALIASES)))
        cmd.add_argument('--work-dir', type=Path)
        if name == 'build':
            cmd.add_argument('--onnx', required=True, type=Path)
            continue
        source = cmd.add_mutually_exclusive_group()
        source.add_argument('--checkpoint', type=Path, help='Trusted .pth (default: SDK weights)')
        cmd.add_argument('--device', default='auto', choices=('cpu', 'cuda', 'auto'))
        cmd.add_argument('--root', '--data', type=Path, default=Path('data/mini_occ18'))
        cmd.add_argument('--limit', type=positive)
        cmd.add_argument('--max-gap-us', type=positive, default=1000000)
        if name == 'train':
            source.add_argument('--resume', type=Path)
            source.add_argument('--scratch', action='store_true')
            cmd.add_argument('--trainable', choices=('heads', 'bev', 'all'))
            cmd.add_argument('--epochs', type=positive, default=1)
            cmd.add_argument('--lr', type=float, default=1.e-5)
            cmd.add_argument('--seed', type=int, default=42)
        if name in ('eval', 'predict'):
            cmd.add_argument('--split', choices=('train', 'val', 'test', 'all'), default='val')
            cmd.add_argument('--onnx', type=Path, help='Unfused graph for ORT + PyTorch plugins')
            cmd.add_argument('--engine', type=Path, action='append', default=[],
                             help='A plan path or "sdk". Repeat for FP16 and INT8.')
            cmd.add_argument('--min-agreement', type=float, help='Minimum OCC agreement per frame')
            cmd.add_argument('--max-gt-drop', type=float, help='Maximum absolute loss on task metrics')
            cmd.add_argument('--save-predictions', action='store_true')
        if name == 'export':
            cmd.add_argument('--fuse', action='store_true', help='Also emit TRT_FusedOccHead')
            cmd.add_argument('--build', action='store_true', help='Compile the exported graph')
            cmd.add_argument('--int8', action='store_true', help='ModelOpt image CNN PTQ on train split')
            cmd.add_argument('--fp16-layer', action='append', default=[], help='Exclude this convolution from PTQ')
    return parser.parse_args()


def inventory(sdk):
    for p in PROFILES.values():
        plan = sdk / 'engine' / (p.engine + '.engine')
        manifest = plan.with_suffix('.engine.manifest.json')
        status = 'missing' if p.engine else 'no plan'
        if plan.is_file() and manifest.is_file():
            tensors = json.loads(manifest.read_text())['tensors']
            def names(group):
                return tuple(t['name'] for t in tensors if t['io'] == group)

            status = 'I/O OK' if names('input') == p.inputs and names('output') == p.outputs else 'I/O MISMATCH'
        weights = Path(p.checkpoint).suffix if (sdk / p.checkpoint).is_file() else ('missing' if p.checkpoint else 'scratch')
        print(f'{p.name:26} {p.task:9} {p.size[0]}x{p.size[1]} '
              f'weights={weights:8} engine={status:13} {p.config}.yaml')
    extra = sdk / 'engine/ckpt_m0_qdq_int8.engine'
    if extra.is_file():
        print('Additional M0 INT8 plan:', extra)
    rest = sorted({path.stem for path in (sdk / 'cfgs').glob('*.yaml')} - {p.config for p in PROFILES.values()})
    if rest:
        print('Additional SDK configs without a dedicated training profile:', ', '.join(rest))


def output_directory(path, sdk):
    path = path.resolve()
    for forbidden in (sdk.resolve(), DEFAULT_SDK.resolve()):
        if path == forbidden or forbidden in path.parents:
            raise ValueError('The SDK directory is read-only. Choose another --work-dir.')
    path.mkdir(parents=True, exist_ok=True)
    return path


def main():
    args = options()
    args.sdk = args.sdk.resolve()
    if args.command == 'list':
        return inventory(args.sdk)
    p = get(args.model)
    args.work_dir = output_directory(args.work_dir or Path('work_dirs/family') / p.name, args.sdk)
    if args.command in ('eval', 'predict'):
        for value in (args.min_agreement, args.max_gt_drop):
            if value is not None and (not 0 <= value <= 1 or not (args.onnx or args.engine)):
                raise ValueError('Use thresholds in [0, 1] with --onnx or --engine')
        if args.min_agreement is not None and p.task == 'det':
            raise ValueError('--min-agreement requires OCC labels')
        if args.max_gt_drop is not None and args.command == 'predict':
            raise ValueError('--max-gt-drop requires eval with ground truth')
    if args.command == 'build':
        from .export import build
        return build(args, p, args.onnx)

    import torch
    from .model import FamilyModel, load
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.command == 'train':
        import math
        if not math.isfinite(args.lr) or args.lr <= 0:
            raise ValueError('Expected a finite positive --lr')
        torch.manual_seed(args.seed)
    if not p.checkpoint and not (args.checkpoint or getattr(args, 'resume', None)
                                 or getattr(args, 'scratch', False)):
        raise ValueError(f'{p.name} has no bundled weights. Train with --scratch or pass --checkpoint.')
    model = FamilyModel(p)
    args.checkpoint = getattr(args, 'resume', None) or args.checkpoint or args.sdk / p.checkpoint
    payload = {} if getattr(args, 'scratch', False) else load(model, args.checkpoint)
    args.checkpoint_frame = payload.get('coordinate_frame', 'lidar' if 'training' in payload else None)
    if args.command == 'convert':
        path = args.work_dir / (p.name + '.pth')
        torch.save(dict(family=p.name, state_dict=model.state_dict(), coordinate_frame=args.checkpoint_frame,
                        source=str(args.checkpoint)), str(path))
        print(path)
        return
    model.to(args.device)
    if args.command == 'train':
        from .pipeline import train
        if args.trainable is None:
            if args.resume:
                args.trainable = payload.get('training', {}).get('trainable')
            else:
                args.trainable = 'all' if args.scratch else 'heads'
        if not args.resume:
            del payload
            payload = {}
        return train(args, model, payload)
    del payload
    if args.command == 'export':
        from .export import export, build
        path = export(args, model)
        if args.build:
            del model
            torch.cuda.empty_cache()
            build(args, p, path)
        return
    from .evaluation import evaluate
    evaluate(args, model)


if __name__ == '__main__':
    main()
