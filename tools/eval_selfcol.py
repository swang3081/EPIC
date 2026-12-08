"""Self-intersection evaluation of a trained model (paper Sec. 4.1, Tab. 1-3; SENC evaluation protocol).

Rolls out the model on SENC's four held-out AMASS sequences in $HOOD_DATA/validation_sequences/pose_sequences
{01_01, 07_02, 104_54, 55_27} (718+113+63+1281 = 2175 frames) for each garment, with the default material of
inference.py / utils.validation.Config (density 0.20022, lame_mu 23600, lame_lambda 44400, bending 3.962e-05,
no wind), then computes per frame:
  - mink_pairs / E_M: non-adjacent intersecting triangle pairs found by the exact GPU separating-axis test of
    criterions/postcvpr/mataug/minkowski_penalty.py, and E_M (used for the tangle events, tools/tangle_events.py);
  - L_self_col (optional, needs SENC's compiled `cmake_example` module + libigl/CGAL): SENC's penetration-volume
    energy at weight 100 / norm l1, as in SENC's validation (the paper's L, %(0.1), %(0.01));
  - cgal (optional, --cgal-bin): exact CGAL triangle-pair intersection count from the `cgal-intersection-check` tool
    of Mesh Untangling (https://github.com/Simulation-Intelligence/Mesh-Untangling; the paper's "pairs/fr." and "%fr.>0").
Aggregates per garment: mean L_self_col, %% frames with L_self_col > 0.1 / > 0.01, pair-count means, %% frames > 0.

Usage:
  python tools/eval_selfcol.py --config epic_stage2 --checkpoint trained_models/epic.pth --name epic \
      [--garments tshirt longskirt dress] [--seqs 01_01 07_02 104_54 55_27] [--cgal-bin /path/to/cgal-intersection-check]
Outputs in <--out>/<name>/ (default outputs/eval_selfcol): <garment>_<seq>.npz (trajectory), <garment>_frames.csv,
<garment>_summary.json.
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('HOOD_PROJECT', ROOT)
sys.path.insert(0, ROOT)
from utils.arguments import load_params  # noqa: E402
from utils.common import move2device  # noqa: E402
from utils.defaults import HOOD_DATA  # noqa: E402
from utils.validation import Config as ValidationConfig  # noqa: E402
from utils.validation import create_one_sequence_dataloader, load_runner_from_checkpoint, \
    update_config_for_validation  # noqa: E402
from utils.cloth_and_material import get_face_connectivity_combined  # noqa: E402
from criterions.postcvpr.mataug.minkowski_penalty import minkowski_energy  # noqa: E402

SEQS = ['01_01', '07_02', '104_54', '55_27']


class Example(dict):
    pass


def load_model(config_name, checkpoint, smpl):
    # load_params registers an OmegaConf resolver and can only be called once per process
    vcfg = ValidationConfig(garment_dict_file='garments_dict.pkl', smpl_model=smpl, separate_arms=False,
                            keep_length=True, energy_type_prob='stvk', collision_eps=4e-3)
    modules, cfg = load_params(config_name)
    cfg = update_config_for_validation(cfg, vcfg)
    _, runner = load_runner_from_checkpoint(checkpoint, modules, cfg)
    return modules, cfg, runner


def rollout(modules, cfg, runner, garment, seq):
    torch.random.manual_seed(0); np.random.seed(0); random.seed(0)
    path = os.path.join(HOOD_DATA, 'validation_sequences', 'pose_sequences', f'{seq}.pkl')
    sequence = move2device(next(iter(create_one_sequence_dataloader(path, garment, modules, cfg))), 'cuda:0')
    traj = runner.valid_rollout(sequence, bare=True)
    return np.asarray(traj['pred']), np.asarray(traj['cloth_faces']), np.asarray(traj['obstacle'])


def load_senc_loss():
    """SENC's penetration-volume energy, if its native module is available."""
    try:
        from criterions.postcvpr.mataug.self_intersection_energy import Criterion as SENCLoss
        return SENCLoss(weight=100, norm='l1')
    except ImportError as e:
        print(f'L_self_col disabled ({e}); build csrc/self_inter to enable it', flush=True)
        return None


def cgal_count(cgal, v, f, tmpdir):
    p = os.path.join(tmpdir, 'frame.obj')
    with open(p, 'w') as fh:
        fh.write(''.join(f'v {x:.9g} {y:.9g} {z:.9g}\n' for x, y, z in v))
        fh.write(''.join(f'f {a + 1} {b + 1} {c + 1}\n' for a, b, c in f))
    out = subprocess.run([cgal, '--obj', p, '--exact'], capture_output=True, text=True).stdout
    return int(re.search(r'intersections_found=(\d+)', out).group(1))


def frame_metrics(pred, faces, senc=None, cgal=None):
    if senc is not None:
        _, _, f_adj_dict, boundary_paths, closed_faces = get_face_connectivity_combined(faces)
    F = torch.tensor(faces, device='cuda')
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for t, v in enumerate(pred):
            pos = torch.tensor(v, dtype=torch.float32, device='cuda')
            l_self = float('nan')
            with torch.no_grad():
                if senc is not None:
                    ex = Example(cloth=SimpleNamespace(pred_pos=pos, closed_faces=closed_faces, f_adj_dict=f_adj_dict,
                                                       boundary_paths=[b.cuda() for b in boundary_paths]))
                    ex.garment_name = 'eval'
                    l_self = float(senc.calc_single(ex))
                em, pairs = minkowski_energy(pos, F)
            rows.append(dict(frame=t, L_self_col=l_self, cgal=cgal_count(cgal, v, faces, tmp) if cgal else -1,
                             mink_pairs=int(pairs.shape[0]), E_M=float(em)))
    return rows


def summarize(rows):
    L = np.array([r['L_self_col'] for r in rows]); C = np.array([r['cgal'] for r in rows])
    M = np.array([r['mink_pairs'] for r in rows])
    out = dict(frames=len(rows), mink_pairs_mean=float(M.mean()), mink_pct_frames_gt0=float(100 * (M > 0).mean()))
    if not np.isnan(L).any():
        out.update(L_self_col_mean=float(L.mean()), L_self_col_mean_x1e3=float(L.mean() * 1e3),
                   pct_above_0_1=float(100 * (L > 0.1).mean()), pct_above_0_01=float(100 * (L > 0.01).mean()))
    if (C >= 0).all():
        out.update(cgal_mean=float(C.mean()), cgal_median=float(np.median(C)),
                   cgal_pct_frames_gt0=float(100 * (C > 0).mean()))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', required=True, help='absolute or relative to $HOOD_DATA')
    ap.add_argument('--name', required=True)
    ap.add_argument('--garments', nargs='+', default=['tshirt', 'longskirt'])
    ap.add_argument('--seqs', nargs='+', default=SEQS)
    ap.add_argument('--no-npz', action='store_true', help='do not save the trajectories (disk)')
    ap.add_argument('--smpl', default='smpl/SMPL_FEMALE.pkl', help='relative to $HOOD_DATA/aux_data')
    ap.add_argument('--out', default=os.path.join(ROOT, 'outputs', 'eval_selfcol'))
    ap.add_argument('--cgal-bin', default=os.environ.get('CGAL_CHECK_BIN'),
                    help='Mesh Untangling cgal-intersection-check executable (optional)')
    ap.add_argument('--no-senc-loss', action='store_true', help='skip SENC\'s L_self_col')
    a = ap.parse_args()
    ckpt = a.checkpoint if os.path.isabs(a.checkpoint) else os.path.join(HOOD_DATA, a.checkpoint)
    out = os.path.join(a.out, a.name)
    senc = None if a.no_senc_loss else load_senc_loss()
    os.makedirs(out, exist_ok=True)

    modules, cfg, runner = load_model(a.config, ckpt, a.smpl)
    for g in a.garments:
        all_rows = []
        per_seq = {}
        for s in a.seqs:
            t0 = time.time()
            pred, faces, body = rollout(modules, cfg, runner, g, s)
            if not a.no_npz:
                np.savez_compressed(f'{out}/{g}_{s}.npz', pred=pred.astype(np.float32), faces=faces)
            t1 = time.time()
            rows = frame_metrics(pred, faces, senc, a.cgal_bin)
            for r in rows:
                r['seq'] = s
            per_seq[s] = summarize(rows)
            all_rows += rows
            print(f'[{a.name}] {g} {s}: {len(rows)} frames, rollout {t1 - t0:.0f}s, metrics {time.time() - t1:.0f}s | '
                  f'{json.dumps(per_seq[s])}', flush=True)
        with open(f'{out}/{g}_frames.csv', 'w') as fh:
            fh.write('seq,frame,L_self_col,cgal,mink_pairs,E_M\n')
            fh.writelines(f"{r['seq']},{r['frame']},{r['L_self_col']:.6e},{r['cgal']},{r['mink_pairs']},{r['E_M']:.6e}\n"
                          for r in all_rows)
        summary = dict(name=a.name, config=a.config, checkpoint=ckpt, garment=g, smpl=a.smpl,
                       all=summarize(all_rows), per_seq=per_seq)
        with open(f'{out}/{g}_summary.json', 'w') as fh:
            json.dump(summary, fh, indent=1)
        print(f'[{a.name}] {g} ALL: {json.dumps(summary["all"])}', flush=True)
