"""Training entry point for EPIC (both stages).

    python train_epic.py config=epic_stage1                       # stage 1: physical energies only, 120k iterations
    python train_epic.py config=epic_stage2                       # stage 2: w*E_M + iBPTT, 70k iterations
    python train_epic.py config=em_stage2                         # ablation: w*E_M without iBPTT
    python train_epic.py config=epic_stage2 ibptt.lam=0.0917 ...  # override any `ibptt:` key on the command line

= SENC's train.py, with validation on SMPL NEUTRAL (epic/val_body.py) and, if the config has an `ibptt:` block, the
inserted, onset-targeted BPTT of epic/inserted_bptt.py installed on the runner. All other command-line arguments
(experiment.max_iter=..., resume=..., ...) are passed through to train.py.
"""
import os
import sys
from dataclasses import asdict

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('HOOD_PROJECT', ROOT)
sys.path.insert(0, ROOT)

import train  # noqa: E402
import runners.postcvpr_space_ext as runner_module  # noqa: E402
from epic import val_body  # noqa: E402
from epic.inserted_bptt import InsertedBPTT, make_ibptt_config  # noqa: E402


def pop_prefixed_args(argv, prefix):
    """Remove `<prefix><key>=<value>` from argv (OmegaConf would reject unknown keys) and return them as a dict."""
    out, keep = {}, []
    for a in argv:
        if a.startswith(prefix) and '=' in a:
            k, v = a[len(prefix):].split('=', 1)
            out[k] = v
        else:
            keep.append(a)
    argv[:] = keep
    return out


def main():
    ib_cli = pop_prefixed_args(sys.argv, 'ibptt.')
    val_body.patch_train()
    _run_epoch = runner_module.run_epoch
    state = {}

    def run_epoch(training_module, aux_modules, dataloader, n_epoch, run_dir, cfg, global_step=None, **kw):
        if 'init' not in state:
            state['init'] = True
            if cfg.get('ibptt', None) is not None or ib_cli:
                icfg = make_ibptt_config(cfg.get('ibptt', None), ib_cli)
                state['ibptt'] = InsertedBPTT(training_module, dataloader.dataset, icfg, run_dir, global_step)
            else:
                print('no `ibptt:` block in the config: regular training loop only', flush=True)
        return _run_epoch(training_module, aux_modules, dataloader, n_epoch, run_dir, cfg, global_step=global_step,
                          **kw)

    runner_module.run_epoch = run_epoch
    train.main()


if __name__ == '__main__':
    main()
