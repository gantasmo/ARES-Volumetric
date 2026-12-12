"""Optimize an ARES RGB-density voxel field directly from calibrated photographs."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from gsplat_benchmark import load_views, save_json


def rays(view):
    y, x = np.mgrid[:view['height'], :view['width']]
    r = np.array(view['R']).reshape(3, 3)
    centre = -r.T @ np.array(view['t'])
    direction = np.stack([(x-view['cx'])/view['fx'], (y-view['cy'])/view['fy'], np.ones_like(x)], -1) @ r
    # ARES world-coordinate conversion; the same volume is used from every camera.
    return (centre*np.array([1, -1, -1])).astype(np.float32), (direction*np.array([1, -1, -1])).astype(np.float32)


def intersect(origins, directions, low, high):
    safe = torch.where(directions.abs() < 1e-8, torch.full_like(directions, 1e-8), directions)
    a, b = (low-origins)/safe, (high-origins)/safe
    entry = torch.minimum(a, b).amax(-1).clamp_min(0)
    end = torch.maximum(a, b).amin(-1)
    return entry, end, end > entry


def field_values(params, sigma_max, quantized=False):
    density = F.softplus(params[3:4]).clamp_max(sigma_max)
    values = torch.cat([params[:3].sigmoid(), torch.log1p(density)/math.log1p(sigma_max)], 0)
    if quantized:
        values = values + ((values*255).round()/255-values).detach()
    return values


def render(values, origins, directions, low, high, sigma_max, samples, jitter=False):
    direction = F.normalize(directions, dim=-1)
    entry, end, hit = intersect(origins, direction, low, high)
    distance = (end-entry).clamp_min(0)
    step = distance/samples
    offsets = torch.rand((len(entry), 1), device=entry.device) if jitter else .5
    t = entry[:, None]+step[:, None]*(torch.arange(samples, device=entry.device)[None]+offsets)
    points = origins[:, None]+direction[:, None]*t[..., None]
    coords = 2*(points-low)/(high-low)-1
    sampled = F.grid_sample(values[None], coords[None, None], mode='bilinear', padding_mode='border', align_corners=True)[0, :, 0].permute(1, 2, 0)
    sigma = torch.expm1(sampled[..., 3]*math.log1p(sigma_max))*hit[:, None]
    optical = sigma*step[:, None]
    transmittance = torch.exp(-torch.cat([torch.zeros_like(optical[:, :1]), optical[:, :-1].cumsum(-1)], -1))
    weights = transmittance*(-torch.expm1(-optical))
    rgb = (weights[..., None]*sampled[..., :3]).sum(1)
    return rgb, weights.sum(-1), (weights*t).sum(-1), weights, t, step


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA PyTorch is required')
    out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
    views = load_views(args.dataset, 'train')
    origins, directions, targets, bound_points = [], [], [], []
    for v in views:
        o, d = rays(v); valid = v['mask']; n = int(valid.sum())
        origins.append(np.broadcast_to(o, (n, 3))); directions.append(d[valid]); targets.append(v['rgb'][valid]/255.)
        sparse = d[valid][::32]
        bound_points.extend([o+sparse*args.near, o+sparse*args.far])
    p = np.concatenate(bound_points)
    low, high = np.quantile(p, .001, axis=0), np.quantile(p, .999, axis=0)
    margin = (high-low)*.02; low -= margin; high += margin
    tensor = lambda a: torch.tensor(a, dtype=torch.float32, device='cuda')
    low_t, high_t = tensor(low), tensor(high)
    all_o, all_d, all_rgb = map(lambda a: tensor(np.concatenate(a)), [origins, directions, targets])
    resolution = min(48, args.resolution)
    field = torch.nn.Parameter(torch.zeros((4, resolution, resolution, resolution), device='cuda'))
    with torch.no_grad(): field[3].fill_(-3.)
    optimizer = torch.optim.Adam([field], lr=.08)
    records=[]; started=time.perf_counter(); torch.cuda.reset_peak_memory_stats()
    for step in range(args.steps):
        target_resolution = args.resolution if step >= args.steps//2 else min(args.resolution, 48 if step < args.steps//4 else 80)
        if target_resolution != resolution:
            resolution = target_resolution
            field = torch.nn.Parameter(F.interpolate(field[None].detach(), size=(resolution,)*3, mode='trilinear', align_corners=True)[0])
            optimizer = torch.optim.Adam([field], lr=.04)
        optimizer.param_groups[0]['lr'] = .08*(.1**(step/args.steps))
        idx = torch.randint(len(all_o), (args.batch,), device='cuda')
        values = field_values(field, args.sigma_max, quantized=step >= args.steps*.8)
        rgb, alpha, _, weights, t, delta = render(values, all_o[idx], all_d[idx], low_t, high_t, args.sigma_max, args.samples, jitter=True)
        loss_rgb = (rgb-all_rgb[idx]).square().mean()
        cw = weights.cumsum(-1)-weights; cwt=(weights*t).cumsum(-1)-weights*t
        distortion = (2*(weights*(t*cw-cwt)).sum(-1)+(weights.square()*delta[:, None]/3).sum(-1)).mean()
        xyz = torch.randint(resolution-1, (1024, 3), device='cuda')
        z, y, x = xyz.unbind(-1)
        base = values[:, z,y,x]
        tv = sum((base-values[:, z+(axis==0), y+(axis==1), x+(axis==2)]).abs().mean() for axis in range(3))
        loss = loss_rgb + args.distortion*distortion + .0001*tv + .00001*values[3].mean()
        if not torch.isfinite(loss): raise RuntimeError('Non-finite volume loss')
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        if (step+1)%100==0 or step==0:
            torch.cuda.synchronize()
            record={'step':step+1,'steps':args.steps,'resolution':resolution,'mse':float(loss_rgb.detach()),'seconds':time.perf_counter()-started}
            records.append(record);save_json(out/'progress.json',record);print(json.dumps(record),flush=True)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-started
    with torch.no_grad():
        values=field_values(field,args.sigma_max,quantized=True)
        quantized=(values.permute(1,2,3,0).cpu().numpy()*255).round().astype(np.uint8)
    # Zero-density samples carry no appearance information.
    quantized[quantized[...,3]==0,:3]=0
    quantized.tofile(out/'volume.rgba')
    metadata={'version':1,'dimensions':[resolution]*3,'min':low.tolist(),'max':high.tolist(),
        'densityMax':args.sigma_max,'order':'zyx-rgba','coordinates':'ares-world','data':'volume.rgba',
        'training':{'method':'direct-voxel-rgb-density','steps':args.steps,'seed':args.seed,'batch':args.batch,
        'samples':args.samples,'depthBounds':[args.near,args.far],'distortionWeight':args.distortion,
        'trainingViews':[v['id'] for v in views],'seconds':elapsed,'gpu':torch.cuda.get_device_name(),
        'peakAllocatedBytes':torch.cuda.max_memory_allocated(),'progress':records}}
    save_json(out/'volume.json',metadata)
    print(json.dumps({'state':'complete','seconds':elapsed,'resolution':resolution}),flush=True)


@torch.no_grad()
def evaluate(args):
    path=Path(args.volume);meta=json.loads(path.read_text());n=meta['dimensions']
    data=np.fromfile(path.parent/meta['data'],np.uint8).reshape(n[2],n[1],n[0],4)
    values=torch.tensor(data.copy(),device='cuda',dtype=torch.float32).permute(3,0,1,2)/255
    low=torch.tensor(meta['min'],device='cuda');high=torch.tensor(meta['max'],device='cuda')
    views=load_views(args.dataset,'test');out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    metrics=[]
    for i,v in enumerate(views):
        o,d=rays(v);d=torch.tensor(d.reshape(-1,3),device='cuda');o=torch.tensor(o,device='cuda').expand_as(d)
        colors=[];alphas=[]
        for start in range(0,len(d),512):
            rgb,a,*_=render(values,o[start:start+512],d[start:start+512],low,high,meta['densityMax'],args.samples)
            colors.append(rgb.cpu());alphas.append(a.cpu())
        rgb=(torch.cat(colors).reshape(v['height'],v['width'],3).clamp(0,1).numpy()*255).round().astype(np.uint8)
        alpha=torch.cat(alphas).reshape(v['height'],v['width']).numpy()
        Image.fromarray(rgb).save(out/f'view-{i}.png');Image.fromarray(v['rgb']).save(out/f'target-{i}.png')
        Image.fromarray((alpha*255).round().astype(np.uint8)).save(out/f'alpha-{i}.png')
        mse=float(np.mean(((rgb.astype(float)-v['rgb'])/255.)[v['mask']]**2))
        metrics.append({'id':v['id'],'psnrDb':-10*math.log10(mse) if mse else None,'alphaAboveHalfFraction':float((alpha[v['mask']]>.5).mean())})
    save_json(out/'evaluation.json',{'views':metrics,'samplesPerRay':args.samples,'decodedVolume':str(path)})


if __name__=='__main__':
    torch.set_num_threads(4)
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('train');p.add_argument('--dataset',required=True);p.add_argument('--out',required=True)
    p.add_argument('--steps',type=int,default=3000);p.add_argument('--resolution',type=int,default=128)
    p.add_argument('--batch',type=int,default=1024);p.add_argument('--samples',type=int,default=192)
    p.add_argument('--near',type=float,default=1);p.add_argument('--far',type=float,default=6)
    p.add_argument('--sigma-max',type=float,default=128);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--distortion',type=float,default=.001)
    p=sub.add_parser('evaluate');p.add_argument('--dataset',required=True);p.add_argument('--volume',required=True);p.add_argument('--out',required=True);p.add_argument('--samples',type=int,default=384)
    args=parser.parse_args()
    if args.command=='train':
        if not (0<args.near<args.far and 8<=args.resolution<=256 and args.steps>0 and args.batch>0 and 8<=args.samples<=1024 and args.sigma_max>0):parser.error('Invalid volume settings')
        train(args)
    else:evaluate(args)
