"""Roll out a trained model on one garment and body motion (CLI version of SENC's inference.py).

Usage:
  python tools/run_inference.py --checkpoint trained_models/epic.pth --garment dress --sequence stretch --n-steps 300
  python tools/run_inference.py --checkpoint trained_models/epic.pth --garment longskirt \
      --sequence $HOOD_DATA/validation_sequences/pose_sequences/01_01.pkl --wind 0 0 0
Outputs: $HOOD_DATA/inference/<config>/<save_name>.pc2 (+ template obj), raw dict in $HOOD_DATA/temp/.
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('HOOD_PROJECT', ROOT)
sys.path.insert(0, ROOT)
from utils.arguments import load_params  # noqa: E402
from utils.common import move2device, pickle_dump  # noqa: E402
from utils.defaults import DEFAULTS  # noqa: E402
from utils.mesh_io import save_as_pc2  # noqa: E402
from utils.validation import Config as ValidationConfig  # noqa: E402
from utils.validation import create_one_sequence_dataloader, load_runner_from_checkpoint, \
    update_config_for_validation  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--config', default='epic_stage2', help='config in configs/ that matches the checkpoint')
p.add_argument('--checkpoint', default='trained_models/epic.pth', help='absolute or relative to $HOOD_DATA')
p.add_argument('--garment', default='dress')
p.add_argument('--sequence', default='stretch', help='name in vto_dataset/smpl_parameters or a .pkl path')
p.add_argument('--smpl', default='smpl/SMPL_NEUTRAL.pkl', help='relative to $HOOD_DATA/aux_data')
p.add_argument('--n-steps', type=int, default=300)
p.add_argument('--bare', action='store_true', help='skip loss terms (faster, no self-intersection metric)')
p.add_argument('--no-fast', action='store_true', help='use the original, slower roll-out code path')
p.add_argument('--compile', action='store_true', help='torch.compile the network: about 4 ms less per frame, but about 25 s of compilation first, '
                    'so it only pays off for several thousand frames')
# defaults = the active material block of inference.py
p.add_argument('--density', type=float, default=0.20022)
p.add_argument('--lame-mu', type=float, default=23600.0)
p.add_argument('--lame-lambda', type=float, default=44400)
p.add_argument('--bending-coeff', type=float, default=3.962e-05)
p.add_argument('--wind', type=float, nargs=3, default=(-5., -3., 5.))
p.add_argument('--save-name', default=None)
a = p.parse_args()

torch.random.manual_seed(0); np.random.seed(0); random.seed(0)

config_dict = dict(density=a.density, lame_mu=a.lame_mu, lame_lambda=a.lame_lambda, bending_coeff=a.bending_coeff,
                   energy_type_prob='stvk', wind=tuple(a.wind), separate_arms=False, keep_length=True,
                   garment_dict_file='garments_dict.pkl', smpl_model=a.smpl, collision_eps=4e-3)
modules, cfg = load_params(a.config)
cfg = update_config_for_validation(cfg, ValidationConfig(**config_dict))
ckpt = a.checkpoint if os.path.isabs(a.checkpoint) else os.path.join(DEFAULTS.data_root, a.checkpoint)
_, runner = load_runner_from_checkpoint(ckpt, modules, cfg)

seq = a.sequence if a.sequence.endswith('.pkl') else str(Path(DEFAULTS.vto_root) / 'smpl_parameters' / f'{a.sequence}.pkl')
sequence = move2device(next(iter(create_one_sequence_dataloader(seq, a.garment, modules, cfg))), 'cuda:0')
if a.compile:
    runner.model._learned_model = torch.compile(runner.model._learned_model, dynamic=True)
t0 = time.perf_counter()
traj = runner.valid_rollout(sequence, bare=a.bare, n_steps=a.n_steps, fast=not a.no_fast)
torch.cuda.synchronize()
dt = time.perf_counter() - t0
print(f"{len(traj['pred'])} frames in {dt:.1f} s: {1e3 * dt / len(traj['pred']):.1f} ms per frame")

save_name = a.save_name or f'{Path(seq).stem}_{a.garment}'
save_dir = os.path.join(DEFAULTS.data_root, 'inference', a.config)
os.makedirs(save_dir, exist_ok=True)
out_path = Path(DEFAULTS.data_root) / 'temp' / f'{save_name}.pkl'
pickle_dump(dict(traj), out_path)
save_as_pc2(out_path, save_dir, save_mesh=True, prefix=save_name)
if 'self_intersection_energy_loss' in traj['metrics']:
    print(f"mean self_intersection_energy_loss: {np.mean(traj['metrics']['self_intersection_energy_loss']):.6e}")
print(f'saved {save_dir}/{save_name}*  (raw: {out_path})')
