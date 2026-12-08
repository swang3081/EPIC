"""Truncated adjoint sweep (BPTT with recompute) of E_M through the cloth-state chain.

A roll-out step j maps its input state (pos, prev_pos, velocity) to the prediction (pred_pos, pred_velocity). For the
sweep, each step's inputs that come from step j-1 are fresh autograd leaves
    P_j = cloth.pos (= pred_pos_{j-1}),  Q_j = cloth.prev_pos (= pos_{j-1}),  V_j = cloth.velocity (= pred_velocity_{j-1}),
so the step graphs are disconnected. Only each step's (detached) input is stored; in the reverse sweep j = J..0 the step
forward is recomputed and one vector-Jacobian product gives
    [g_theta, g_P_j, g_Q_j, g_V_j] = VJP_j( dL_j + <g_P_{j+1}, d pred_pos_j> + <g_V_{j+1}, d pred_velocity_j>
                                                 + <g_Q_{j+1}, d pos_j> ),
i.e. reverse-mode differentiation of the live chain, split at the step boundaries. With truncation T > 0 every source
step keeps its own adjoint, which is dropped T steps before the source (paper Eq. 8: nabla^[T]).
Not differentiated across frames, as in the regular SENC step: explicit_acc, the discrete edge sets, the collision solve.

The recompute forwards run with is_training=False, so the feature normalisers do not accumulate statistics.
"""
import copy

import torch

from utils.common import add_field_to_pyg_batch
from utils.normalization import Normalizer

MINK = 'minkowski_penalty'


def clone_batch(b):
    """Batch.clone() shares _slice_dict / _inc_dict, which the runner and the model update in place every step."""
    c = b.clone()
    c._slice_dict = copy.deepcopy(b._slice_dict)
    c._inc_dict = copy.deepcopy(b._inc_dict)
    return c


def add_pred_and_acc(runner, s):
    """runners/postcvpr_space_ext.py: forward, the part between the collision solve and the space edges."""
    s = add_field_to_pyg_batch(s, 'pred_pos', s['cloth'].pos, 'cloth', 'pos')
    s['cloth'].pred_pos.requires_grad = True
    energy = 0
    for k in runner.mcfg.force_names:
        energy += runner.criterion_dict[k](s)['loss']
    denergy_dx = torch.autograd.grad(energy, s['cloth'].pred_pos)[0]
    acc = -denergy_dx / s['cloth'].v_mass
    s['cloth'].pred_pos.grad = None
    s = add_field_to_pyg_batch(s, 'explicit_acc', acc, 'cloth', 'pos')
    return s


class AdjointSweep:
    def __init__(self, runner, trunc):
        self.runner = runner
        self.trunc = int(trunc)
        self.params = [p for p in runner.parameters() if p.requires_grad]
        self.recompute_err = 0.
        self._np = None

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def norm(gs):
        gs = [g for g in gs if g is not None]
        if not gs:
            return 0.
        return float(torch.sqrt(sum((g.double() ** 2).sum() for g in gs)))

    def _accumulate(self, gp):
        for p, g in zip(self.params, gp):
            if g is None:
                continue
            if p.grad is None:
                p.grad = g.clone()
            else:
                p.grad += g

    def _vjp(self, step, seeds, retain):
        outs = [o for o, _ in seeds]
        gouts = [g for _, g in seeds]
        leaves = step['leaves']
        inputs = self.params + [l for _, l in leaves]
        gr = torch.autograd.grad(outs, inputs, gouts, retain_graph=retain, allow_unused=True)
        gp = gr[:len(self.params)]
        gl = {n: g for (n, _), g in zip(leaves, gr[len(self.params):]) if g is not None}
        return gp, gl

    @staticmethod
    def _out_seeds(step, adj):
        """(output, grad) pairs of step j from the leaf grads of step j+1."""
        seeds = []
        if 'P' in adj:
            seeds.append((step['out_pred_pos'], adj['P']))
        if 'V' in adj:
            seeds.append((step['out_pred_vel'], adj['V']))
        if 'Q' in adj:
            seeds.append((step['out_pos'], adj['Q']))
        return seeds

    # ------------------------------------------------------------------ normaliser state
    def _norm_params(self):
        if self._np is None:
            self._np = [p for m in self.runner.model.modules() if isinstance(m, Normalizer) for p in m.parameters()]
        return self._np

    def norm_state(self):
        return [p.detach().clone() for p in self._norm_params()]

    def load_norm_state(self, st):
        with torch.no_grad():
            for p, v in zip(self._norm_params(), st):
                p.copy_(v)

    # ------------------------------------------------------------------ recompute
    def _materialize(self, step):
        """Recompute the forward of roll-out step j from its stored input, with leaves for the chained inputs."""
        s = clone_batch(step['inp'])
        cl = s['cloth']
        leaves = []
        if step['j'] > 0:
            P = cl.pos.requires_grad_(True)
            V = cl.velocity.requires_grad_(True)
            leaves = [('P', P), ('Q', cl.prev_pos.requires_grad_(True)), ('V', V)]
        s = self.runner.model(s, is_training=False)
        s.cloth_obj = self.runner.cloth_obj
        crit = self.runner.criterion_dict[MINK]
        chained = crit(s)['loss']                              # w * E_M of the prediction
        cl = s['cloth']
        self.recompute_err = max(self.recompute_err, float((cl.pred_pos.detach() - step['pred_ref']).abs().max()))
        return dict(leaves=leaves, chained=chained, out_pred_pos=cl.pred_pos, out_pred_vel=cl.pred_velocity,
                    out_pos=cl.pos)

    # ------------------------------------------------------------------ sweep
    def sweep(self, steps, sources):
        """Accumulate d(sum_{k in sources} w E_M(x_k)) / d theta into param.grad.

        steps[j] = dict(j, inp (detached input batch of step j), pred_ref); sources = step indices.
        With trunc > 0 each source has its own adjoint, dropped `trunc` steps before the source; otherwise one
        combined adjoint. Returns per-step gradient norms (diagnostics)."""
        trunc = self.trunc
        split = trunc > 0
        per_step = [dict(g_theta=0., g_state=0.) for _ in steps]
        if not sources:
            return per_step
        final_norm = self.norm_state()
        live = {}
        for j in range(max(sources), -1, -1):
            if j in sources:
                live.setdefault(j if split else 'all', {})
            if trunc > 0:
                for k in [k for k in live if k - j > trunc]:
                    del live[k]
            work = [k for k in live if live[k] or k == j or (k == 'all' and j in sources)]
            if not work:
                continue
            st = self._materialize(steps[j])
            gsum, state_n = None, 0.
            for n, k in enumerate(work):
                seeds = self._out_seeds(st, live[k])
                if k == j or (k == 'all' and j in sources):
                    seeds.append((st['chained'], torch.ones_like(st['chained'])))
                gp, gl = self._vjp(st, seeds, retain=n < len(work) - 1)
                self._accumulate(gp)
                gsum = list(gp) if gsum is None else [a if b is None else (b if a is None else a + b)
                                                      for a, b in zip(gsum, gp)]
                state_n += self.norm(list(live[k].values())) ** 2
                live[k] = gl if j > 0 else {}
            per_step[j]['g_theta'] = self.norm(gsum)
            per_step[j]['g_state'] = state_n ** 0.5
            del st
        self.load_norm_state(final_norm)
        return per_step
