"""GPU Gaussian baseline and common image evaluation for calibrated ARES captures."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

C0 = 0.28209479177387814


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def load_views(path, split):
    path = Path(path)
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('convention') != 'opencv-world-to-camera':
        raise ValueError('Expected the ARES calibrated capture convention')
    views = []
    for record in data['views']:
        if record['split'] != split:
            continue
        v = dict(record)
        raw = (path.parent / v['image']).read_bytes()
        if v.get('rgbSha256') and hashlib.sha256(raw).hexdigest() != v['rgbSha256']:
            raise ValueError('Capture image digest mismatch')
        v['rgb'] = np.frombuffer(raw, np.uint8).reshape(v['height'], v['width'], 3).copy()
        v['mask'] = (np.fromfile(path.parent / v['maskFile'], np.uint8).reshape(v['height'], v['width']) > 0
                     if v.get('maskFile') else np.ones((v['height'], v['width']), bool))
        if not v['mask'].any():
            raise ValueError('Empty valid image domain')
        views.append(v)
    if not views:
        raise ValueError('Capture has no ' + split + ' views')
    return views


def camera(v, device):
    view = torch.eye(4, device=device)
    view[:3, :3] = torch.tensor(v['R'], device=device).reshape(3, 3)
    view[:3, 3] = torch.tensor(v['t'], device=device)
    # gsplat samples pixel centres at x+0.5; the capture uses integer centres.
    k = torch.tensor([[v['fx'], 0, v['cx'] + .5], [0, v['fy'], v['cy'] + .5], [0, 0, 1]], device=device)
    return view[None], k[None]


def ssim_map(x, y):
    """11-pixel Gaussian SSIM, sigma 1.5, population covariance, valid windows."""
    axis = torch.arange(11, device=x.device, dtype=x.dtype) - 5
    kernel = torch.exp(-axis.square() / (2 * 1.5 ** 2))
    kernel /= kernel.sum()
    weight = (kernel[:, None] * kernel[None, :])[None, None].repeat(3, 1, 1, 1)
    moments = F.conv2d(torch.cat([x, y, x*x, y*y, x*y], 0), weight, groups=3)
    mx, my, xx, yy, xy = moments.chunk(5, dim=0)
    vx, vy, cov = xx-mx*mx, yy-my*my, xy-mx*my
    return ((2*mx*my+.01**2)*(2*cov+.03**2) /
            ((mx*mx+my*my+.01**2)*(vx+vy+.03**2))).mean(1)[0]


def valid_windows(mask):
    return F.avg_pool2d(mask.float()[None, None], 11, stride=1)[0, 0] >= 1-1e-6


def load_ply_points(path):
    """Read ASCII or binary little-endian vertex XYZ (+ optional RGB) from a sparse COLMAP/Nerfstudio PLY."""
    raw = Path(path).read_bytes()
    marker = b'end_header\n'
    idx = raw.find(marker)
    if idx < 0:
        marker = b'end_header\r\n'
        idx = raw.find(marker)
    if idx < 0:
        raise ValueError(f'Invalid PLY header: {path}')
    header = raw[:idx].decode('ascii', errors='strict').splitlines()
    body = raw[idx + len(marker):]
    fmt = 'ascii'
    n_verts = 0
    in_vert = False
    props = []
    for line in header:
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == 'format':
            fmt = parts[1]
        elif parts[0] == 'element':
            in_vert = parts[1] == 'vertex'
            if in_vert:
                n_verts = int(parts[2])
        elif parts[0] == 'property' and in_vert:
            props.append((parts[1], parts[2]))
    if n_verts <= 0:
        raise ValueError(f'PLY contains no vertices: {path}')
    names = [p[1] for p in props]
    if fmt == 'ascii':
        lines = body.decode('ascii', errors='strict').splitlines()[:n_verts]
        cols = np.array([[float(x) for x in ln.split()[:len(props)]] for ln in lines], dtype=np.float32)
        xyz = np.stack([cols[:, names.index('x')], cols[:, names.index('y')], cols[:, names.index('z')]], axis=1)
        if all(c in names for c in ('red', 'green', 'blue')):
            rgb = np.stack([cols[:, names.index('red')], cols[:, names.index('green')], cols[:, names.index('blue')]], axis=1)
            if rgb.max() > 1.0:
                rgb = rgb / 255.0
        else:
            rgb = np.full((n_verts, 3), 0.5, dtype=np.float32)
        return xyz, np.clip(rgb, 0.0, 1.0)
    if fmt != 'binary_little_endian':
        raise ValueError(f'Unsupported PLY format: {fmt}')
    dtype_map = {'char': '<i1', 'int8': '<i1', 'uchar': '<u1', 'uint8': '<u1',
                 'short': '<i2', 'int16': '<i2', 'ushort': '<u2', 'uint16': '<u2',
                 'int': '<i4', 'int32': '<i4', 'uint': '<u4', 'uint32': '<u4',
                 'float': '<f4', 'float32': '<f4', 'double': '<f8', 'float64': '<f8'}
    dt = np.dtype([(name, dtype_map[t]) for t, name in props])
    arr = np.frombuffer(body, dtype=dt, count=n_verts)
    xyz = np.stack([arr['x'], arr['y'], arr['z']], axis=1).astype(np.float32)
    if all(c in names for c in ('red', 'green', 'blue')):
        rgb = np.stack([arr['red'], arr['green'], arr['blue']], axis=1).astype(np.float32)
        if rgb.max() > 1.0:
            rgb = rgb / 255.0
    else:
        rgb = np.full((n_verts, 3), 0.5, dtype=np.float32)
    return xyz, np.clip(rgb, 0.0, 1.0)


def initial_parameters_from_ply(ply_path, device):
    """Standard 3DGS initialization from SfM sparse point cloud with nearest-neighbor scale."""
    xyz, rgb = load_ply_points(ply_path)
    n = len(xyz)
    pts = torch.tensor(xyz, dtype=torch.float32, device=device)
    # Estimate per-point isotropic scale from 3-NN distances in chunks to stay memory-light.
    scales = torch.empty((n,), dtype=torch.float32, device=device)
    chunk = 2048
    for i in range(0, n, chunk):
        d2 = torch.cdist(pts[i:i + chunk], pts).square()
        vals, _ = torch.topk(d2, k=min(4, n), largest=False)
        nn_d2 = vals[:, 1:].mean(dim=1) if vals.shape[1] > 1 else torch.full((vals.shape[0],), 0.01, device=device)
        scales[i:i + chunk] = nn_d2.clamp_min(1e-7).sqrt()
    scale3 = scales[:, None].repeat(1, 3)
    q = torch.zeros((n, 4), dtype=torch.float32, device=device); q[:, 0] = 1.0
    rgb_t = torch.tensor(rgb, dtype=torch.float32, device=device)
    return torch.nn.ParameterDict({
        'means': torch.nn.Parameter(pts),
        'quats': torch.nn.Parameter(q),
        'scales': torch.nn.Parameter(scale3.log()),
        'opacities': torch.nn.Parameter(torch.full((n,), math.log(.1/.9), device=device)),
        'sh0': torch.nn.Parameter(((rgb_t[:, None, :]-.5)/C0)),
        'shN': torch.nn.Parameter(torch.zeros((n, 15, 3), device=device)),
    })


def initial_parameters(views, count, near, far, seed, device):
    rng = np.random.default_rng(seed)
    means, colors, scales = [], [], []
    # Initialization uses training pixels only, with log-uniform camera depth.
    assignments = rng.integers(len(views), size=count)
    for i, v in enumerate(views):
        n = int((assignments == i).sum())
        if not n:
            continue
        ys, xs = np.nonzero(v['mask'])
        selected = rng.integers(len(xs), size=n)
        x, y = xs[selected], ys[selected]
        z = np.exp(rng.uniform(math.log(near), math.log(far), n))
        pc = np.stack([(x-v['cx'])/v['fx']*z, (y-v['cy'])/v['fy']*z, z], 1)
        r = np.array(v['R']).reshape(3, 3)
        means.append((pc-np.array(v['t'])) @ r)
        colors.append(v['rgb'][y, x]/255.)
        scales.append(np.repeat((z / max(v['fx'], v['fy']) * 1.5)[:, None], 3, axis=1))
    tensor = lambda a: torch.tensor(a, dtype=torch.float32, device=device)
    xyz, rgb, scale = map(np.concatenate, [means, colors, scales])
    q = np.zeros((count, 4)); q[:, 0] = 1
    return torch.nn.ParameterDict({
        'means': torch.nn.Parameter(tensor(xyz)),
        'quats': torch.nn.Parameter(tensor(q)),
        'scales': torch.nn.Parameter(tensor(np.log(scale))),
        'opacities': torch.nn.Parameter(torch.full((count,), math.log(.1/.9), device=device)),
        'sh0': torch.nn.Parameter(tensor((rgb[:, None, :]-.5)/C0)),
        'shN': torch.nn.Parameter(torch.zeros((count, 15, 3), device=device)),
    })


def render(params, v, degree=3):
    from gsplat import rasterization
    view, k = camera(v, params['means'].device)
    return rasterization(means=params['means'], quats=params['quats'],
        scales=params['scales'].exp(), opacities=params['opacities'].sigmoid(),
        colors=torch.cat([params['sh0'], params['shN']], 1),
        viewmats=view, Ks=k, width=v['width'], height=v['height'],
        sh_degree=degree, packed=False, near_plane=.01, far_plane=1e6,
        rasterize_mode='classic', backgrounds=torch.zeros((1, 3), device=view.device))


def save_model(params, directory, degree):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    arrays = {
        'positions': params['means'],
        'rotations': F.normalize(params['quats'], dim=-1)[:, [1, 2, 3, 0]],
        'scales': params['scales'].exp(), 'opacities': params['opacities'].sigmoid(),
        'colors': params['sh0'][:, 0]*C0+.5,
        'sh': params['shN'][:, :((degree+1)**2-1)],
    }
    files = {}
    for name, tensor in arrays.items():
        arr = tensor.detach().cpu().numpy().astype('<f4')
        if not np.isfinite(arr).all():
            raise ValueError('Non-finite trained parameter: ' + name)
        files[name] = name + '.f32'; arr.tofile(directory / files[name])
    save_json(directory / 'model.json', {'version': 1, 'count': len(params['means']),
              'shDegree': degree, 'coordinates': 'capture-world', 'files': files})


def load_model(path, device):
    path = Path(path); meta = json.loads(path.read_text(encoding='utf-8'))
    n, degree = meta['count'], meta['shDegree']
    def array(name, shape):
        a = np.fromfile(path.parent / meta['files'][name], '<f4').reshape(shape)
        if not np.isfinite(a).all():
            raise ValueError('Non-finite model parameter')
        return torch.tensor(a, device=device)
    rgb = array('colors', (n, 3))
    return {'means': array('positions', (n, 3)),
            'quats': array('rotations', (n, 4))[:, [3, 0, 1, 2]],
            'scales': array('scales', (n, 3)).clamp_min(1e-12).log(),
            'opacities': torch.logit(array('opacities', (n,)).clamp(1e-7, 1-1e-7)),
            'sh0': ((rgb-.5)/C0)[:, None],
            'shN': array('sh', (n, (degree+1)**2-1, 3))}, degree


def train(args):
    from gsplat.strategy import DefaultStrategy
    from gsplat.strategy.ops import reset_opa
    import gsplat
    if not torch.cuda.is_available():
        raise RuntimeError('The Gaussian benchmark requires CUDA-enabled PyTorch')
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cuda:0')
    views = load_views(args.dataset, 'train')
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    if args.init_ply:
        params = initial_parameters_from_ply(args.init_ply, device)
        init_desc = f'Sparse SfM point cloud ({Path(args.init_ply).name}) with 3-NN isotropic scales'
        method_id = 'gsplat-default-strategy-ply-init'
    else:
        params = initial_parameters(views, args.init_count, args.near, args.far, args.seed, device)
        init_desc = 'Training-pixel rays with log-uniform depth; sampled RGB initializes SH DC'
        method_id = 'gsplat-default-strategy-frustum-init'
    centers = np.array([-np.array(v['R']).reshape(3, 3).T @ np.array(v['t']) for v in views])
    scene_scale = max(float(np.linalg.norm(centers-centers.mean(0), axis=1).max()), .1)
    rates = {'means': .00016*scene_scale, 'quats': .001, 'scales': .005,
             'opacities': .05, 'sh0': .0025, 'shN': .0025/20}
    optimizers = {k: torch.optim.Adam([p], lr=rates[k], eps=1e-15) for k, p in params.items()}

    class FixedDefaultStrategy(DefaultStrategy):
        """Work around gsplat 1.5.3 operator precedence bug (`step % reset_every == 0 & step > 0`)."""
        def step_post_backward(self, params, optimizers, state, step, info, packed=False):
            super().step_post_backward(params, optimizers, state, step, info, packed=packed)
            if (step > 0 and step < self.refine_stop_iter and step >= self.refine_start_iter
                    and self.reset_every > 0 and step % self.reset_every == 0):
                reset_opa(params=params, optimizers=optimizers, state=state, value=self.prune_opa * 2.0)

    strategy = FixedDefaultStrategy(refine_stop_iter=min(15000, int(args.steps*.75)))
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=scene_scale)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizers['means'], gamma=.01**(1/args.steps))
    targets = [torch.tensor(v['rgb']/255., dtype=torch.float32, device=device)[None] for v in views]
    masks = [torch.tensor(v['mask'], device=device) for v in views]
    windows = [valid_windows(mask) for mask in masks]
    rng = np.random.default_rng(args.seed+1)
    checkpoints = sorted(set([x for x in [1000, 3000, 7000, args.steps] if x <= args.steps]))
    training = {'method': method_id, 'gsplat': gsplat.__version__,
        'torch': torch.__version__, 'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(),
        'seed': args.seed, 'steps': args.steps, 'initialSplats': len(params['means']),
        'depthInterval': [args.near, args.far], 'trainingViews': [v['id'] for v in views],
        'sceneScale': scene_scale, 'learningRates': rates,
        'strategy': vars(strategy), 'opacityResetFixed': True, 'ssimWeight': .2,
        'initialization': init_desc,
        'checkpoints': []}
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start = time.perf_counter()
    for step in range(args.steps):
        i = int(rng.integers(len(views))); degree = min(3, step//1000)
        rgb, _, info = render(params, views[i], degree)
        strategy.step_pre_backward(params, optimizers, state, step, info)
        l1 = (rgb[0][masks[i]]-targets[i][0][masks[i]]).abs().mean()
        ss = ssim_map(rgb.permute(0, 3, 1, 2), targets[i].permute(0, 3, 1, 2))
        loss = .8*l1 + .2*(1-ss[windows[i]].mean()) if windows[i].any() else l1
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite training loss')
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        if not len(params['means']):
            raise RuntimeError('Densification removed all primitives')
        if (step+1) % 100 == 0 or step == 0:
            torch.cuda.synchronize()
            progress = {'state': 'training', 'step': step+1, 'steps': args.steps,
                'splats': len(params['means']), 'loss': float(loss.detach()),
                'elapsedSeconds': time.perf_counter()-start}
            save_json(out / 'progress.json', progress)
            print(json.dumps(progress), flush=True)
        if step+1 in checkpoints:
            torch.cuda.synchronize(); elapsed = time.perf_counter()-start
            checkpoint = out / f'step-{step+1}'
            save_model(params, checkpoint, degree)
            training['checkpoints'].append({'step': step+1, 'splats': len(params['means']),
                'elapsedSeconds': elapsed, 'model': f'step-{step+1}/model.json'})
            save_json(out / 'training.json', training)
    torch.cuda.synchronize()
    training.update(trainingSeconds=time.perf_counter()-start,
                    peakTrainingAllocatedBytes=torch.cuda.max_memory_allocated())
    save_json(out / 'training.json', training)
    save_json(out / 'progress.json', {'state': 'complete', 'step': args.steps})


@torch.no_grad()
def evaluate(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    params, degree = load_model(args.model, 'cuda:0')
    views = load_views(args.dataset, 'test')
    for v in views[:1]:
        for _ in range(5):
            render(params, v, degree)
    timings = []; records = []
    for i, v in enumerate(views):
        for _ in range(10):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(); rgb, alpha, _ = render(params, v, degree); end.record()
            torch.cuda.synchronize(); timings.append(start.elapsed_time(end))
        arr = np.floor(rgb[0].clamp(0, 1).cpu().numpy()*255+.5).astype(np.uint8)
        Image.fromarray(arr).save(out / f'view-{i}.png')
        a = alpha[0, ..., 0].cpu().numpy().astype('<f4'); a.tofile(out / f'alpha-{i}.f32')
        records.append({'id': v['id'], 'image': f'view-{i}.png', 'alpha': f'alpha-{i}.f32'})
    save_json(out / 'render.json', {'views': records, 'renderer': 'gsplat CUDA classic',
        'gpu': torch.cuda.get_device_name(), 'renderMedianMs': float(np.median(timings)),
        'renderP95Ms': float(np.percentile(timings, 95)), 'renderSamples': len(timings),
        'parameterBytes': sum(p.numel()*p.element_size() for p in params.values())})


def psnr(sse, values):
    return None if not values or sse == 0 else -10*math.log10(sse/values)


@torch.no_grad()
def score(args):
    # CPU evaluation gives every representation the same integer-image metrics.
    spec = json.loads(Path(args.spec).read_text(encoding='utf-8'))
    views = load_views(spec['dataset'], 'test'); result = []
    for method in spec['methods']:
        records = []; total_sse = total_values = 0
        for i, v in enumerate(views):
            target = v['rgb']/255.
            image = np.array(Image.open(Path(method['renders']) / f'view-{i}.png').convert('RGB'))/255.
            if image.shape != target.shape:
                raise ValueError('Evaluation image dimensions differ')
            valid = v['mask']; squared = (image-target)**2
            sse = float(squared[valid].sum()); values = int(valid.sum())*3
            total_sse += sse; total_values += values
            source_coverage = np.array(Image.open(Path(spec['aresCoverage']) / f'coverage-{i}.png'))[..., 0] > 0
            common = valid & source_coverage
            x = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)[None]
            y = torch.tensor(target, dtype=torch.float32).permute(2, 0, 1)[None]
            windows = valid_windows(torch.tensor(valid))
            ss = float(ssim_map(x, y)[windows].mean()) if windows.any() else None
            record = {'id': v['id'], 'validPixels': int(valid.sum()), 'psnrDb': psnr(sse, values),
                'ssim': ss, 'aresSurfacePixels': int(common.sum()),
                'aresSurfacePsnrDb': psnr(float(squared[common].sum()), int(common.sum())*3)}
            alpha_file = Path(method['renders']) / f'alpha-{i}.f32'
            if alpha_file.exists():
                alpha = np.fromfile(alpha_file, '<f4').reshape(valid.shape)
                record['alphaAboveHalfFraction'] = float((alpha[valid] >= .5).mean())
            records.append(record)
        result.append({**method, 'pooledPsnrDb': psnr(total_sse, total_values),
            'meanSsim': float(np.mean([r['ssim'] for r in records if r['ssim'] is not None])),
            'views': records})
    save_json(args.out, {'schema': 'ares-image-comparison-v1', 'methods': result,
        'metricDomain': 'All valid rectified target pixels; black ARES background retained',
        'ssim': '11x11 Gaussian, sigma 1.5, population covariance; fully valid windows',
        'aresSurfaceDomain': 'Same ARES geometry coverage mask for every method'})


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('train')
    p.add_argument('--dataset', required=True); p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=7000); p.add_argument('--init-count', type=int, default=16000)
    p.add_argument('--init-ply', default=None, help='Optional sparse SfM PLY (e.g. sparse_pc.ply) for 3DGS initialization')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--near', type=float, default=1); p.add_argument('--far', type=float, default=6)
    p = sub.add_parser('evaluate')
    p.add_argument('--dataset', required=True); p.add_argument('--model', required=True); p.add_argument('--out', required=True)
    p = sub.add_parser('score')
    p.add_argument('--spec', required=True); p.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.command == 'train' and (args.steps < 1 or args.init_count < 1 or not 0 < args.near < args.far):
        parser.error('Positive steps/count and ordered depth bounds are required')
    {'train': train, 'evaluate': evaluate, 'score': score}[args.command](args)


if __name__ == '__main__':
    main()
