"""Re-run train.py's built-in validation (distance to simulated GT, val/*) for one checkpoint.

Usage: python tools/val_checkpoint.py config=epic_stage2 ckpt=<path relative to $HOOD_DATA or absolute>
           [val_smpl=smpl/SMPL_NEUTRAL.pkl]   # validation body; NEUTRAL = the body the SENC GT was simulated on
"""
import os
import sys

import torch
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('HOOD_PROJECT', ROOT)
sys.path.insert(0, ROOT)
cli = OmegaConf.from_cli()
sys.argv = [sys.argv[0], f'config={cli.config}']
from utils.arguments import load_params  # noqa: E402
from utils.defaults import HOOD_DATA  # noqa: E402
from utils.validation import load_runner_from_checkpoint  # noqa: E402
from epic import val_body  # noqa: E402

modules, config = load_params()
ckpt = cli.ckpt if os.path.isabs(cli.ckpt) else os.path.join(HOOD_DATA, cli.ckpt)
_, runner = load_runner_from_checkpoint(ckpt, modules, config)
runner = runner.to('cuda:0')
seqs = val_body.create_val_dataset(config, modules, cli.get('val_smpl', val_body.VAL_SMPL))
base = os.path.basename(ckpt)
step = int(base.split('_')[1].split('.')[0]) if base.startswith('step_') else 0
torch.manual_seed(0)
runner.validation(seqs, step, result_dir=None)
