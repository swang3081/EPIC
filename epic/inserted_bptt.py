"""Inserted, onset-targeted BPTT (iBPTT), paper Sec. 3.3-3.4 and Alg. 1.

The regular SENC stage-2 loop is unchanged (same samples, losses w*E_M + L_phys, roll-out lengths, optimizer and
scheduler steps). On top of it:

1. Onset buffer D (no grad). At iteration `gen_start` and then every `refresh_every` iterations, the current model is
   rolled out in inference mode from frame 0 on `n_rollouts` training motions (motion / garment / betas / material
   drawn as the dataloader / runner draw them), up to L frames, whole-sequence view, without truncation. The detector
   counts the non-adjacent intersecting pairs c_t of every frame (rest-mesh pairs excluded). Frame i is the input cloth
   state of roll-out step i (the prediction of step i-1). An onset is a frame f with c_f > 0 whose `quiet` preceding
   frames have c = 0 (Eq. 5). For each onset with f - m >= 2 the input state of step f - m (prev_pos, pos, i.e. with
   velocity) is stored as a start, with everything needed to rebuild it as a training sample. Garments on which E_M is
   disabled (skip_garments) are not stored. D is replaced at every refresh.
2. Inserted gradient g_b. Every N iterations from `start` on (D non-empty), a start is drawn uniformly from D and
   rebuilt (epic/onsets.py). It is rolled out dynamically (velocity kept, target = lookup[i], regular time step;
   collision solve at step 0 as in the runner) for up to K steps. A step "fires" when its prediction has c > 0; the
   roll-out stops at step k0 + G - 1 (k0 = first firing step) or at the first step with c > P (excluded). Sources =
   the firing steps up to there on which E_M is non-zero (Eq. 6). g_b = gradient of the summed w*E_M of the sources
   through the state chain, truncated T steps before each source (Eq. 7, epic/adjoint.py). No physical terms.
3. Update. lambda * g_b is added to the gradient of the FIRST optimizer step of the iteration, after backward and
   before clipping (Eq. 9). No extra optimizer or scheduler step.
4. No normaliser accumulation in either kind of roll-out (all forwards with is_training=False); asserted.
5. RNG isolation. All random draws of the harness use their own numpy / torch / CUDA RNG states (seed 57 + 1000); the
   main loop's RNG streams are restored afterwards, so iBPTT does not shift the main loop's draws.

Logs: <run dir>/ibptt_log.jsonl (config, one line per refresh, per inserted gradient, per main step with an
insertion or in calib mode), tensorboard scalars ibptt/*.
"""
import json
import os
import time
from dataclasses import dataclass, asdict, fields

import numpy as np
import torch
from torch_geometric.data import HeteroData

from utils.common import NodeType, add_field_to_pyg_batch
from epic.adjoint import AdjointSweep, MINK, add_pred_and_acc, clone_batch
from epic.onsets import MAT_KEYS, OnsetDetector

SEED = 57 + 1000


@dataclass
class IBPTTConfig:
    refresh_every: int = 1000   # iterations between onset-buffer refreshes
    gen_start: int = 500        # first refresh at iteration gen_start
    n_rollouts: int = 32        # gradient-free roll-outs per refresh
    L: int = 128                # max frames per roll-out (capped by the motion's training range)
    quiet: int = 3              # onset: c > 0 after >= `quiet` intersection-free frames
    m: int = 5                  # start = state m frames before the onset
    growth: int = 10            # logged growth profile: c over frames f .. f + growth
    N: int = 10                 # one inserted gradient every N iterations
    start: int = 500            # first inserted gradient at iteration `start`
    K: int = 20                 # max inserted roll-out steps
    G: int = 5                  # stop at k0 + G - 1; sources = firing steps up to there
    P: int = 100                # max pair count of a source step (roll-out stops above it)
    T: int = 10                 # adjoint truncation (steps back from each source)
    lam: float = 0.             # scale of g_b (0.0917 in the paper; see `calib`)
    calib: bool = False         # log the unclipped gradient norm of every main optimizer step (lambda calibration)
    check_tol: float = 1e-5     # rebuild consistency asserts (m)
    log_every: int = 50         # stdout summary period (iterations)


def make_ibptt_config(yaml_block, cli):
    """IBPTTConfig defaults < `ibptt:` block of the yaml < `ibptt.<key>=<value>` on the command line."""
    types = {f.name: f.type for f in fields(IBPTTConfig)}
    kw = {}
    for src in (dict(yaml_block or {}), cli):
        for k, v in src.items():
            assert k in types, f'unknown ibptt key {k}'
            t = types[k]
            kw[k] = (str(v).lower() in ('1', 'true', 'yes')) if t is bool else t(v)
    return IBPTTConfig(**kw)


class RNGScope:
    """Own numpy / torch / CUDA RNG states for the harness; the caller's states are restored on exit."""

    def __init__(self, seed, device):
        self.device = torch.device(device)
        st = np.random.get_state()
        np.random.seed(seed)
        self.np = np.random.get_state()
        np.random.set_state(st)
        g = torch.Generator()
        g.manual_seed(seed)
        self.cpu = g.get_state()
        cur = torch.cuda.get_rng_state(self.device)
        torch.cuda.manual_seed(seed)
        self.cuda = torch.cuda.get_rng_state(self.device)
        torch.cuda.set_rng_state(cur, self.device)

    def __enter__(self):
        self._saved = (np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state(self.device))
        np.random.set_state(self.np)
        torch.set_rng_state(self.cpu)
        torch.cuda.set_rng_state(self.cuda, self.device)

    def __exit__(self, *exc):
        self.np, self.cpu, self.cuda = (np.random.get_state(), torch.get_rng_state(),
                                        torch.cuda.get_rng_state(self.device))
        np.random.set_state(self._saved[0])
        torch.set_rng_state(self._saved[1])
        torch.cuda.set_rng_state(self._saved[2], self.device)
        return False


class InsertedBPTT:
    """Patches a SENC runner instance (runner.forward, runner.optimizer_step) with iBPTT."""

    def __init__(self, runner, dataset, cfg: IBPTTConfig, run_dir, start_step):
        self.runner = runner
        self.dataset = dataset
        self.cfg = cfg
        self.start = start_step
        self.step = start_step
        self.device = runner.mcfg.device
        assert MINK in runner.criterion_dict, 'iBPTT needs the minkowski_penalty criterion in the config'
        self.mink = runner.criterion_dict[MINK]
        self.skip_garments = set(getattr(self.mink, 'skip_garments', ()))
        self.det = OnsetDetector(runner, dataset, cfg.K, cfg.check_tol)
        self.adj = AdjointSweep(runner, cfg.T)
        self.params = self.adj.params
        self.rng = RNGScope(SEED, self.device)
        self.buffer = []
        self.n_refresh = 0
        self.pending = None          # (g_b, info) waiting for the next main optimizer step
        self.main_rec = None
        self.n_inserted = 0
        self.n_fired = 0
        self._recent = []

        self.log_f = open(os.path.join(run_dir, 'ibptt_log.jsonl'), 'a')
        self._log({'type': 'config', 'step': self.step, 'cfg': asdict(cfg),
                   'main_lookup_steps': self.det.main_lookup, 'inserted_lookup_steps': self.det.lookup,
                   'dataset_len': dataset._len, 'skip_garments': sorted(self.skip_garments)})
        print(f'iBPTT config: {asdict(cfg)}; main lookup_steps {self.det.main_lookup} (unchanged), inserted samples '
              f'lookup_steps {self.det.lookup}', flush=True)

        self._inner_forward = runner.forward
        runner.forward = self.forward
        runner.optimizer_step = self.optimizer_step

    # ------------------------------------------------------------------ utils
    def _log(self, d):
        self.log_f.write(json.dumps(d) + '\n')
        self.log_f.flush()

    def _scalar(self, k, v):
        if self.runner.writer is not None and not self.runner.debug:
            self.runner.writer.add_scalar(k, v, self.step)

    def _norm_same(self, snap):
        return all(torch.equal(a, b) for a, b in zip(snap, self.adj.norm_state()))

    # ---------------------------------------------------------- onset buffer
    @torch.no_grad()
    def refresh(self):
        runner, c, det = self.runner, self.cfg, self.det
        torch.cuda.synchronize()
        t0 = time.time()
        snap = self.adj.norm_state()
        was_training = runner.model.training
        runner.model.eval()
        buffer, rollouts = [], []
        with self.rng:
            for _ in range(c.n_rollouts):
                fname, garment, n_train = det.draw_motion()
                seq = det.loader.sequence_loader.load_sequence(fname)       # random betas, as in the dataset
                betas = np.array(seq['betas'], copy=True)
                n = min(c.L, n_train, seq['body_pose'].shape[0] - 2)
                sample = HeteroData()
                sample = det.ws_loader.garment_builder.build(sample, det.slice_seq(seq, 0, n + 2), 0, garment)
                sample = det.ws_loader.body_builder.build(sample, det.slice_seq(seq, 0, n + 2), 0)
                sequence = det.to_batch(sample, fname, garment)
                sequence = add_field_to_pyg_batch(sequence, 'iter', [0], 'cloth', reference_key=None)
                sequence = runner.add_cloth_obj(sequence)                    # random material, once per roll-out
                material = {key: sequence['cloth'][key].clone() for key in MAT_KEYS}
                pinned = (sequence['cloth'].vertex_type[:, 0] == NodeType.HANDLE)
                meta = dict(fname=fname, garment=garment, betas=betas, material=material,
                            energy_type=sequence['cloth'].energy_type,
                            rest_pos=sequence['cloth'].rest_pos.clone(), pinned=pinned)
                stats = self._onset_rollout(sequence, n, garment, meta, buffer)
                stats.update(fname=fname, garment=garment, n=n)
                rollouts.append(stats)
        runner.model.train(was_training)
        torch.set_grad_enabled(True)
        same = self._norm_same(snap)
        assert same, 'iBPTT: normaliser statistics changed during the onset roll-outs'
        torch.cuda.synchronize()
        t = time.time() - t0

        self.buffer = buffer
        self.n_refresh += 1
        onsets = [o for r in rollouts for o in r['onsets']]
        cls = [o['cls'] for o in onsets]
        n_j, n_g, n_n = cls.count('jump'), cls.count('gradual'), cls.count('never')
        self._log(dict(type='refresh', step=self.step, n=self.n_refresh, t=t, buffer=len(buffer),
                       frames=sum(r['frames'] for r in rollouts), n_onsets=len(onsets),
                       onsets_per_rollout=len(onsets) / c.n_rollouts, jump=n_j, gradual=n_g, never=n_n,
                       gradual_share=(n_g / (n_j + n_g) if n_j + n_g else None), norm_unchanged=same,
                       rollouts=rollouts))
        self._scalar('ibptt/buffer', len(buffer))
        self._scalar('ibptt/onsets_per_rollout', len(onsets) / c.n_rollouts)
        self._scalar('ibptt/t_refresh', t)
        print(f'iBPTT refresh @ {self.step}: {len(onsets)} onsets in {c.n_rollouts} roll-outs '
              f'(jump {n_j} / gradual {n_g} / never>P {n_n}), {len(buffer)} starts, {t:.1f} s', flush=True)

    def _onset_rollout(self, sequence, n, garment, meta, buffer):
        """runners/postcvpr_space_ext.py:_rollout without truncation; detector on every frame; onset starts."""
        runner, c, det = self.runner, self.cfg, self.det
        faces = sequence['cloth'].faces_batch.T
        pin = meta['pinned']
        prev_out = None
        pairs = [None] * (n + 1)       # pairs[i] = frame i (input of step i; frame n = last prediction)
        states = {}
        for i in range(n):
            state = runner.collect_sample_wholeseq(sequence, i, prev_out)
            if i >= 1:
                pairs[i] = det.count_pairs(state['cloth'].pos, faces, garment)
            if i >= 2:                                 # candidate start states (onsets filtered below)
                states[i] = dict(
                    cloth_prev=state['cloth'].prev_pos.clone(), cloth_pos=state['cloth'].pos.clone(),
                    obs_prev=state['obstacle'].prev_pos.clone(), obs_pos=state['obstacle'].pos.clone(),
                    obs_target=state['obstacle'].target_pos.clone(),
                    pin_pos=state['cloth'].pos[pin].clone(), pin_target=state['cloth'].target_pos[pin].clone())
            if i == 0:
                state = runner.collision_solver.solve(state)
            state = add_field_to_pyg_batch(state, 'pred_pos', state['cloth'].pos, 'cloth', 'pos')
            with torch.enable_grad():
                state['cloth'].pred_pos.requires_grad = True
                energy = 0
                for k in runner.mcfg.force_names:
                    energy += runner.criterion_dict[k](state)['loss']
                denergy_dx = torch.autograd.grad(energy, state['cloth'].pred_pos)[0]
            acc = -denergy_dx / state['cloth'].v_mass
            state['cloth'].pred_pos.grad = None
            state = add_field_to_pyg_batch(state, 'explicit_acc', acc, 'cloth', 'pos')
            state = runner.add_space_neighbors(state)
            state = runner.model(state, is_training=False)
            prev_out = state.clone()
        pairs[n] = det.count_pairs(prev_out['cloth'].pred_pos, faces, garment)

        onsets, n_starts = [], 0
        for f in range(1 + c.quiet, n + 1):
            if pairs[f] > 0 and all(pairs[f - q] == 0 for q in range(1, c.quiet + 1)):
                prof = pairs[f:f + c.growth + 1]
                k_exc = next((k for k, v in enumerate(prof) if v > c.P), None)
                cls = 'never' if k_exc is None else ('jump' if k_exc <= 2 else 'gradual')
                s = f - c.m
                stored = s >= 2 and garment not in self.skip_garments
                onsets.append(dict(f=f, profile=prof, k_exceed=k_exc, cls=cls, start=(s if s >= 2 else None),
                                   stored=stored))
                if stored:
                    buffer.append(dict(meta=meta, idx=s, onset=f, profile=prof, **states[s]))
                    n_starts += 1
        return dict(frames=n, onsets=onsets, starts=n_starts, clean_frames=sum(1 for v in pairs[1:] if v == 0),
                    max_pairs=max(pairs[1:]) if n >= 1 else 0)

    # ------------------------------------------------------ inserted gradient
    def _collect(self, sample, i, prev):
        """Dynamic start: velocity kept, target = lookup[i], regular time step."""
        sc = self.runner.sample_collector
        s = sample.clone()
        s = sc.copy_from_prev(s, prev)
        s = sc.lookup2target(s, i)
        s = sc.add_velocity(s, prev)
        s = sc.add_timestep(s, self.runner.mcfg.regular_ts)
        return s

    def inserted(self):
        runner, c, det, adj = self.runner, self.cfg, self.det, self.adj
        torch.cuda.synchronize()
        t0 = time.time()
        snap = adj.norm_state()
        saved_grads = [p.grad for p in self.params]
        for p in self.params:
            p.grad = None
        adj.recompute_err = 0.
        with self.rng:
            e = self.buffer[np.random.randint(len(self.buffer))]
            m = e['meta']
            sample, err_obs, err_pin = det.build_sample(e, [self.step])
            k_avail = det.n_frames(m['fname']) - e['idx'] - 2
            K = min(c.K, k_avail, det.lookup)
            sample = runner.add_cloth_obj(sample)
            faces = sample['cloth'].faces_batch.T
            garment = m['garment']
            steps, sources, pairs, mink_pairs = [], [], [], []
            first, stop = None, 'K'
            prev = None
            for i in range(K):
                s = self._collect(sample, i, prev)
                if i == 0:
                    s = runner.collision_solver.solve(s)
                for d in (s._slice_dict['cloth'], s._inc_dict['cloth']):
                    d.pop('explicit_acc', None)
                s = add_pred_and_acc(runner, s)
                s = runner.add_space_neighbors(s)
                inp = clone_batch(s).detach()
                with torch.no_grad():
                    s = runner.model(s, is_training=False)
                    s.cloth_obj = runner.cloth_obj
                    self.mink(s)
                    ne = int(self.mink.last_num_pairs)
                    npairs = det.count_pairs(s['cloth'].pred_pos, faces, garment)
                steps.append(dict(j=i, inp=inp, pred_ref=s['cloth'].pred_pos.detach()))
                pairs.append(npairs)
                mink_pairs.append(ne)
                prev = s.detach()
                del s
                if npairs > 0:
                    if first is None:
                        first = i
                    if npairs > c.P:
                        stop = 'P'
                        break
                    if ne > 0:
                        sources.append(i)
                    if i >= first + c.G - 1:
                        stop = 'G'
                        break
            t_fwd = time.time() - t0
            per_step = adj.sweep(steps, sources) if sources else []
        g_b = [None if p.grad is None else p.grad.detach().clone() for p in self.params]
        for p, g in zip(self.params, saved_grads):
            p.grad = g
        gb_norm = adj.norm(g_b)
        same = self._norm_same(snap)
        assert same, 'iBPTT: normaliser statistics changed during the inserted roll-out'
        torch.cuda.synchronize()
        t = time.time() - t0
        self.n_inserted += 1
        info = dict(type='inserted', step=self.step, n=self.n_inserted, motion=m['fname'], garment=garment,
                    frame=e['idx'], onset=e['onset'], K=K, steps=len(steps), first_fire=first, stop=stop,
                    pairs=pairs, mink_pairs=mink_pairs, sources=sources, g_b=gb_norm,
                    g_theta_step=[ps['g_theta'] for ps in per_step], recompute_err=adj.recompute_err,
                    err_obs=err_obs, err_pin=err_pin, norm_unchanged=same, t=t, t_fwd=t_fwd)
        if sources:
            self.n_fired += 1
            self.pending = (g_b, info)
        else:
            self._log(info)       # no source: nothing is added
        return info

    # ------------------------------------------------------- runner patches
    def optimizer_step(self, loss_dict, optimizer=None, scheduler=None):
        """runners/postcvpr.py: optimizer_step, plus lam * g_b added before the clipping."""
        if optimizer is None:
            return
        runner = self.runner
        loss = sum(loss_dict.values())
        optimizer.zero_grad()
        loss.backward()
        if self.cfg.calib or self.pending is not None:
            g_main = self.adj.norm([p.grad for p in self.params])
            self.main_rec['g_main'].append(g_main)
        if self.pending is not None:
            g_b, info = self.pending
            self.pending = None
            dot = 0.
            for p, g in zip(self.params, g_b):
                if g is None:
                    continue
                if p.grad is not None:
                    dot += float((p.grad.double() * g.double()).sum())
                    p.grad.add_(g, alpha=self.cfg.lam)
                else:
                    p.grad = self.cfg.lam * g
            cos = dot / (g_main * info['g_b']) if g_main > 0 and info['g_b'] > 0 else None
            info.update(g_main=g_main, cos=cos, lam=self.cfg.lam, lam_g_b=self.cfg.lam * info['g_b'],
                        g_sum=self.adj.norm([p.grad for p in self.params]), roll=len(self.main_rec['g_main']) - 1)
            self._log(info)
            self._scalar('ibptt/g_b', info['g_b'])
            self._scalar('ibptt/g_main', g_main)
            if cos is not None:
                self._scalar('ibptt/cos', cos)
            self.main_rec['inserted'] = True
        if runner.mcfg.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(runner.model.parameters(), runner.mcfg.grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

    def forward(self, sample, roll_steps=1, optimizer=None, scheduler=None):
        self.step += 1
        c = self.cfg
        since = self.step - self.start
        rec = dict(type='main', step=self.step, roll_steps=roll_steps, g_main=[], inserted=False)
        if since >= c.gen_start and (since - c.gen_start) % c.refresh_every == 0:
            self.refresh()
        ins = None
        if optimizer is not None and since >= c.start and since % c.N == 0 and self.buffer:
            self.pending = None
            ins = self.inserted()
        t0 = time.time()
        self.main_rec = rec
        ld = self._inner_forward(sample, roll_steps=roll_steps, optimizer=optimizer, scheduler=scheduler)
        rec['t_main'] = time.time() - t0
        if self.pending is not None:            # no optimizer step consumed it
            g_b, info = self.pending
            self.pending = None
            info.update(dropped=True)
            self._log(info)
        if c.calib or rec['inserted']:
            if ins is not None:
                rec['t_inserted'] = ins['t']
            self._log(rec)
        self._recent.append((rec, ins))
        if len(self._recent) >= c.log_every:
            ins_l = [i for _, i in self._recent if i is not None]
            fired = [i for i in ins_l if i['sources']]
            print(f'iBPTT @ {self.step}: buffer {len(self.buffer)}, inserted {len(ins_l)} (fired {len(fired)}), '
                  f'median |g_b| {np.median([i["g_b"] for i in fired]) if fired else float("nan"):.3g}, '
                  f'{np.mean([r["t_main"] for r, _ in self._recent]):.3f} s/main step, '
                  f'{np.mean([i["t"] for i in ins_l]) if ins_l else float("nan"):.2f} s/inserted '
                  f'(totals: {self.n_inserted} inserted, {self.n_fired} fired)', flush=True)
            self._recent = []
        return ld
