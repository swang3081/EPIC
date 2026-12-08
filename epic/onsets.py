"""Intersection detector, training-motion draws and onset-state rebuild for inserted BPTT.

OnsetDetector owns two twins of the training Loader (sharing its garments and SMPL models):
  - `ws_loader`: whole-sequence view, no noise; used for the gradient-free onset roll-outs from frame 0;
  - `loader`: the training view with lookup_steps >= K, so that a stored onset state can be rebuilt as a training
    sample with K future body frames (the main loop's own dataset and lookup_steps are not touched).
"""
import numpy as np
import torch
from torch_geometric.data import Batch, HeteroData

from criterions.postcvpr.mataug.minkowski_penalty import intersecting_pairs
from datasets.postcvpr import Loader
from utils.common import NodeType, add_field_to_pyg_batch, move2device

# per-sample material fields drawn by runner.add_cloth_obj; copied from the onset roll-out into the rebuilt sample
MAT_KEYS = ['density', 'lame_mu', 'lame_mu_input', 'lame_lambda', 'lame_lambda_input', 'bending_coeff',
            'bending_coeff_input', 'stiffness', 'stiffness_input', 'k_stretch', 'k_stretch_input', 'k_shear',
            'k_shear_input', 'wind']


class OnsetDetector:
    def __init__(self, runner, dataset, K, check_tol=1e-5):
        self.runner = runner
        self.dataset = dataset
        self.device = runner.mcfg.device
        self.check_tol = check_tol
        tl = dataset.loader
        gb, bb = tl.garment_builder, tl.body_builder
        mcfg = gb.mcfg
        assert mcfg.restpos_scale_min == mcfg.restpos_scale_max == 1., 'rest-pos scaling not supported'
        ws_mcfg = mcfg.copy()
        ws_mcfg.wholeseq = True
        ws_mcfg.noise_scale = 0.
        self.ws_loader = Loader(ws_mcfg, gb.garments_dict, bb.smpl_model, gb.garment_smpl_model_dict, bb.obstacle_dict)
        la_mcfg = mcfg.copy()
        la_mcfg.lookup_steps = max(int(K), int(mcfg.lookup_steps))
        self.loader = Loader(la_mcfg, gb.garments_dict, bb.smpl_model, gb.garment_smpl_model_dict, bb.obstacle_dict)
        self.main_lookup = int(mcfg.lookup_steps)
        self.lookup = int(la_mcfg.lookup_steps)
        self.rest_pairs = {}        # garment -> face pairs that already intersect in the rest mesh
        self.max_err = {'obstacle': 0., 'pinned': 0.}
        self._n_frames = {}

    # ------------------------------------------------------------------ detector
    def _rest_pairs(self, garment):
        if garment not in self.rest_pairs:
            gd = self.loader.garment_builder.garments_dict[garment]
            v = torch.tensor(gd['rest_pos'], dtype=torch.float32, device=self.device)
            f = torch.tensor(gd['faces'], dtype=torch.long, device=self.device)
            pairs, _ = intersecting_pairs(v, f)
            self.rest_pairs[garment] = pairs
        return self.rest_pairs[garment]

    def count_pairs(self, pos, faces, garment):
        """Non-adjacent intersecting triangle pairs, not counting pairs that already intersect at rest."""
        pairs, _ = intersecting_pairs(pos, faces)
        rest = self._rest_pairs(garment)
        if pairs.shape[0] == 0 or rest.shape[0] == 0:
            return pairs.shape[0]
        F = faces.shape[0]
        return int((~torch.isin(pairs[:, 0] * F + pairs[:, 1], rest[:, 0] * F + rest[:, 1])).sum())

    # ------------------------------------------------------------------ data
    def n_frames(self, fname):
        if fname not in self._n_frames:
            self._n_frames[fname] = int(self.loader.sequence_loader.load_sequence(fname)['body_pose'].shape[0])
        return self._n_frames[fname]

    def draw_motion(self):
        """(motion, garment, n training frames) of a random training sample, length-weighted as the dataloader."""
        ds = self.dataset
        item = np.random.randint(ds._len)
        fname, _, garment = ds._find_idx(item)
        fi = int(np.searchsorted(np.cumsum(ds.all_lens), item, side='right'))
        return fname, garment, ds.all_lens[fi]

    @staticmethod
    def slice_seq(seq, a, b):
        out = dict(seq)
        for k in ['body_pose', 'global_orient', 'transl']:
            out[k] = seq[k][a:b]
        return out

    def to_batch(self, sample, fname, garment):
        sample['sequence_name'] = fname
        sample['garment_name'] = garment
        return move2device(Batch.from_data_list([sample]), self.device)

    # ------------------------------------------------------------------ rebuild
    def build_sample(self, e, iter_value):
        """Rebuild the training sample of an onset entry (motion / frame / garment / betas) with the dataset's own
        Loader, copy its material, replace the cloth state by the stored one, and assert that body and pinned
        vertices match the roll-out the state came from."""
        m = e['meta']
        tol = self.check_tol
        seq = self.loader.sequence_loader.load_sequence(m['fname'])
        seq['betas'] = m['betas'].copy()
        sample = HeteroData()
        sample = self.loader.garment_builder.build(sample, seq, e['idx'], m['garment'], is_training=True)
        sample = self.loader.body_builder.build(sample, seq, e['idx'])
        sample = self.to_batch(sample, m['fname'], m['garment'])

        cl, ob = sample['cloth'], sample['obstacle']
        err_obs = max(float((ob.prev_pos - e['obs_prev']).abs().max()),
                      float((ob.pos - e['obs_pos']).abs().max()),
                      float((ob.lookup[:, 0] - e['obs_target']).abs().max()))
        pin = m['pinned']
        assert torch.equal(cl.vertex_type[:, 0] == NodeType.HANDLE, pin)
        err_pin = 0.
        if int(pin.sum()) > 0:
            err_pin = max(float((cl.pos[pin] - e['pin_pos']).abs().max()),
                          float((cl.lookup[pin, 0] - e['pin_target']).abs().max()))
        assert err_obs <= tol, f'onset rebuild: obstacle mismatch {err_obs:.3e} m ({m["fname"]}, frame {e["idx"]})'
        assert err_pin <= tol, f'onset rebuild: pinned mismatch {err_pin:.3e} m ({m["fname"]}, frame {e["idx"]})'
        assert torch.equal(cl.rest_pos, m['rest_pos']), 'onset rebuild: rest_pos mismatch'
        self.max_err['obstacle'] = max(self.max_err['obstacle'], err_obs)
        self.max_err['pinned'] = max(self.max_err['pinned'], err_pin)

        cl.prev_pos = e['cloth_prev'].clone()
        cl.pos = e['cloth_pos'].clone()
        sample = add_field_to_pyg_batch(sample, 'iter', iter_value, 'cloth', reference_key=None)
        for k, v in m['material'].items():
            add_field_to_pyg_batch(sample, k, v.clone(), 'cloth', reference_key=None, one_per_sample=True)
        sample['cloth']._mapping['energy_type'] = list(m['energy_type'])
        return sample, err_obs, err_pin
