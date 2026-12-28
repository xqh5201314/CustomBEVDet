"""Scene-aware, one-frame-at-a-time execution for training and validation."""
import torch

from ..geometry import calibration_for, grid_frame
from ..taxonomy import UNKNOWN
from .geometry import pairs, prepare


def frames(args, split, profile=None):
    batch = pairs(args.root, split, args.max_gap_us, profile.adj_num if profile else 1)
    if not batch:
        raise ValueError(f'Empty split: {split}')
    batch = batch[:args.limit]
    conventions = {grid_frame(calibration_for(args.root, f)) for f, _ in batch}
    if len(conventions) != 1:
        raise ValueError('Cannot mix Ego and LiDAR grids')
    args.coordinate_frame = conventions.pop()
    if getattr(args, 'checkpoint_frame', None) not in (None, args.coordinate_frame):
        raise ValueError('Checkpoint and dataset grid frames differ')
    return batch


def inputs(root, profile, pair, device, history=None):
    frame, previous = pair
    if profile.temporal and previous is not None and history is None:
        raise ValueError('A temporal pair needs previous features')
    tensors = prepare(root, frame, profile, previous if profile.temporal else None)
    if profile.temporal:
        grid = profile.grid
        shape = (1, profile.adj_num, profile.temporal_channels, grid, grid)
        tensors['adj_feats'] = history['adj_feats'] if previous is not None else torch.zeros(shape)
        if tensors['adj_feats'].shape != shape:
            raise ValueError(f'Expected adj_feats with shape {shape}')
    if profile.stereo:
        h, w = profile.size
        tensors['prev_stereo_feat'] = (history['curr_stereo_feat'] if previous is not None
                                       else torch.zeros(6, profile.stereo_channels, h // 4, w // 4))
    return {k: tensors[k].to(device) for k in profile.inputs}


def cache(out, profile=None, history=None):
    """Advance a single backend's history. Pass history=None at sequence starts."""
    state = {k: v.detach().float() for k, v in out.items()
             if k in ('curr_bevfeat', 'curr_stereo_feat')}
    if 'curr_bevfeat' in state:
        current = state['curr_bevfeat'].unsqueeze(1)
        count = profile.adj_num if profile else 1
        if count == 1:
            queue = current
        elif history is None:
            queue = current.expand(-1, count, -1, -1, -1).contiguous()
        else:
            queue = torch.cat((current, history['adj_feats'][:, :count-1]), dim=1)
        state['adj_feats'] = queue
    return state


def training_inputs(args, model, pair):
    history = None
    if model.profile.temporal and pair[1] is not None:
        with torch.no_grad():
            # Replay the real history oldest first using the current weights.
            records = pair[1] if isinstance(pair[1], list) else [pair[1]]
            model.eval()
            for i in reversed(range(len(records))):
                earlier = records[i+1:] or None
                previous = inputs(args.root, model.profile, (records[i], earlier), args.device, history)
                history = cache(model(previous), model.profile, history)
    return inputs(args.root, model.profile, pair, args.device, history)


def train_mode(model, mode):
    # Keep BN running statistics of the six-view pretrained networks stable
    # for partial fine-tuning. In full mode BN learns from all six views.
    model.train(mode == 'all')
    for name, module in model.named_children():
        active = (mode == 'all' or mode == 'bev' and name.startswith(('img_bev', 'pre_process', 'voxel_encoder'))
                  or name.endswith('_head'))
        module.requires_grad_(active)
        if active:
            module.train()
        elif name == 'voxel_encoder':
            module.occ_head.requires_grad_(True).train()


def train(args, model, checkpoint):
    from ..geometry import write_json
    from ..resume import capture_rng_state, restore_rng_state
    from .targets import target, losses

    batch = frames(args, 'train', model.profile)
    train_mode(model, args.trainable)
    params = [v for v in model.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    start, steps = 0, 0
    config = dict(trainable=args.trainable, root=str(args.root.resolve()),
                  max_gap_us=args.max_gap_us, limit=args.limit, lr=args.lr,
                  samples=[(f.get('scene'), f['timestamp']) for f, _ in batch])
    if args.resume:
        if checkpoint.get('training') != config:
            raise ValueError('Resume requires the original training options and sample order')
        optimizer.load_state_dict(checkpoint['optimizer'])
        start, steps = checkpoint['epoch'], checkpoint['steps']
        restore_rng_state(checkpoint)
    if start >= args.epochs:
        raise ValueError('--epochs must exceed the completed epoch count')
    checkpoint.clear()
    for epoch in range(start + 1, args.epochs + 1):
        records = []
        for index in torch.randperm(len(batch)).tolist():
            pair = batch[index]
            optimizer.zero_grad(set_to_none=True)
            feed = training_inputs(args, model, pair)
            train_mode(model, args.trainable)
            gt = target(args.root, pair[0], model.profile)
            if 'occ' in gt and not gt['occ'].ne(UNKNOWN).any():
                raise ValueError(f'No visible OCC supervision: {pair[0]["timestamp"]}')
            losses_by_name = losses(model(feed), gt, model.profile)
            total = sum(losses_by_name.values())
            if not torch.isfinite(total):
                raise FloatingPointError(f'Non-finite loss: {pair[0]["timestamp"]}')
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(params, 5.)
            if not torch.isfinite(norm):
                raise FloatingPointError('Non-finite gradient')
            optimizer.step()
            steps += 1
            record = dict(step=steps, timestamp=pair[0]['timestamp'], grad_norm=norm.item(),
                          **{k: v.item() for k, v in losses_by_name.items()})
            print(epoch, record)
            records.append(record)
        write_json(args.work_dir / f'epoch_{epoch}.json', records)
        tmp = args.work_dir / 'last.pth.tmp'
        torch.save(dict(state_dict=model.state_dict(), family=model.profile.name, training=config,
                        coordinate_frame=args.coordinate_frame,
                        epoch=epoch, steps=steps, optimizer=optimizer.state_dict(),
                        rng_state=capture_rng_state()), str(tmp))
        tmp.replace(args.work_dir / 'last.pth')
