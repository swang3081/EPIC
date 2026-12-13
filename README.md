<div align="center">

# EPIC: Robust Self-Intersection Handling via Early Prevention in Neural Cloth Simulation

[Sinan Wang](https://sinanw.com/),
[Zhouyingcheng Liao](https://zycliao.com/),
[Jinjin He](https://jinjinhe2001.github.io/),
[Yuchen Sun](https://yuchen-sun-cg.github.io/),
[Duowen Chen](https://cdwj.github.io/),
[Jihun Yu](https://www.linkedin.com/in/jihun-yu-260bb17/),
[Taku Komura](https://i.cs.hku.hk/~taku/),
[Bo Zhu](https://faculty.cc.gatech.edu/~bozhu/)

[Project page](https://swang3081.github.io/EPIC/) | [Video](https://swang3081.github.io/EPIC/#video) | [Paper](https://arxiv.org/abs/2612.16189)

<img src="docs/static/images/fig1_teaser.jpg" width="100%">

<em>Compared with SENC, a state-of-the-art method for self-collision handling in neural cloth simulation, and with NeDO without
its classical collision filter, EPIC substantially reduces cloth self-intersections. Numbers: intersecting triangle pairs; pink:
inner side of the cloth.</em>

</div>

---

## TL;DR

A small crossing between cloth layers can grow into a tangle that persists for many frames. Classical simulators
*prevent* crossings; neural simulators so far *repair* them after the fact, when separating the layers is already
ambiguous. **EPIC brings early prevention into learning**: it corrects crossings while they are still shallow, when a
small local correction moves the layers back to their original sides.

- **Minkowski separation penalty $E_M$**: a per-frame loss that penalizes the penetration depth of every intersecting
  triangle pair (GPU spatial hash + exact separating-axis test). It is 12–63× faster to evaluate than SENC's
  penetration-volume loss.
- **Inserted, onset-targeted BPTT (iBPTT)**: roll-outs start a few frames before intersection *onsets*, and $E_M$
  from the early growth of each crossing is backpropagated through the preceding predictions.

On SENC's benchmark, EPIC has **~40× fewer** intersecting triangle pairs on a t-shirt, **~10×** fewer on a long
skirt and **~28×** fewer on a dress, and spends **8× fewer frames tangled** on the long skirt.

Unlike [NeDO](https://zhoujingyu.com/nedo/), a concurrent learned solver that incorporates a classical collision filter
during inference, EPIC supports end-to-end differentiation through simulation roll-outs without explicit collision
filtering: inference is a single network prediction per frame.

<div align="center">
<img src="docs/static/images/pipeline.jpg" width="100%">
</div>

## Results

<div align="center">
<img src="docs/static/images/fig5_qualitative.jpg" width="100%">

<em>Full view and 2.5× close-up. All baselines leave crossed folds or panels folded through the cloth; EPIC has no
intersection in every case. Green: triangles of intersecting pairs; numbers: intersecting pairs of the whole garment (↓).</em>
</div>

| Method | t-shirt pairs/frame ↓ | t-shirt % frames > 0 ↓ | long skirt pairs/frame ↓ | long skirt % frames > 0 ↓ | dress pairs/frame ↓ | dress % frames > 0 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| HOOD | 159 | 85.8 | 51.0 | 32.2 | 38.8 | 45.5 |
| SENC | 61.2 | 88.3 | 24.8 | 50.6 | 14.8 | 62.8 |
| ContourCraft loss | 19.7 | 29.0 | 591 | 81.6 | 212 | 25.4 |
| **EPIC (ours)** | **1.48** | **15.2** | **2.31** | **6.4** | **0.526** | **5.5** |

<sub>SENC's four held-out sequences (2175 frames). Exact CGAL intersecting-pair counts. EPIC and the ContourCraft loss: mean over five stage-2 checkpoints (50k–70k); HOOD and SENC: released models.</sub>

More results, side-by-side videos and the ablation are on the **[project page](https://swang3081.github.io/EPIC/)**.

---

## Repository structure

EPIC keeps SENC's network, data pipeline and physical energies unchanged. The contribution is the loss and the training
scheme. The repository is SENC's code base plus the EPIC components:

```
EPIC/
├── train_epic.py                 # training entry point (stage 1 and stage 2, with iBPTT)
├── epic/                         # EPIC components
│   ├── inserted_bptt.py          #   iBPTT: onset buffer, inserted roll-outs, gradient injection (Alg. 1)
│   ├── adjoint.py                #   truncated adjoint sweep (BPTT with recompute) through the cloth-state chain
│   ├── onsets.py                 #   intersection detector, motion draws, onset-state rebuild
│   └── val_body.py               #   validation on SMPL NEUTRAL (the body of the SENC ground truth)
├── criterions/postcvpr/mataug/
│   └── minkowski_penalty.py      # Minkowski separation penalty E_M
├── configs/
│   ├── epic_stage1.yaml          # stage 1: physical energies only, 120k iterations
│   ├── epic_stage2.yaml          # stage 2: w*E_M + iBPTT, 70k iterations   <- EPIC
│   └── em_stage2.yaml            # ablation: w*E_M without iBPTT
├── tools/
│   ├── eval_selfcol.py           # self-intersection metrics on the benchmark sequences
│   ├── tangle_events.py          # tangle-event statistics from the per-frame metrics
│   ├── val_checkpoint.py         # distance to simulated ground truth (validation set)
│   └── run_inference.py          # roll out a model on a garment + motion, export .pc2/.obj
├── docs/                         # project page (GitHub Pages)
└── models/ runners/ datasets/ utils/ ...   # SENC / HOOD code base (unchanged)
```

## 1. Installation

We tested with Python 3.10, PyTorch 2.x (CUDA) and a single GPU (the code uses `cuda:0`).

```bash
conda create -n epic python=3.10 -y
conda activate epic

# PyTorch for your CUDA version, see https://pytorch.org
pip install torch torchvision

# PyTorch Geometric: SENC uses an API that was removed after 2.4
pip install torch_geometric==2.4.0
pip install torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-<version>+<cuda>.html

pip install "numpy==1.26.4" smplx pandas scipy scikit-learn networkx einops omegaconf munch tqdm matplotlib \
            tensorboardX wandb huepy
pip install "git+https://github.com/facebookresearch/pytorch3d.git"
```

EPIC's training and inference **do not need** SENC's compiled self-intersection module. It is only used by the
evaluation to compute SENC's penetration-volume metric $\mathcal{L}$ (optional):

```bash
pip install libigl            # igl.copyleft.cgal
pip install ./csrc/self_inter # module `cmake_example`
```

For the exact CGAL pair counts reported in the paper (optional), build `cgal-intersection-check` from
[Mesh Untangling](https://github.com/Simulation-Intelligence/Mesh-Untangling) and pass it to the evaluation with
`--cgal-bin`. Without it, the evaluation reports the pair count of EPIC's GPU detector (`mink_pairs`), which closely
tracks the CGAL count.

## 2. Data

We train and evaluate on the original SENC data, which uses the [HOOD](https://github.com/dolorousrtur/hood) data layout:

1. **SENC training data**: download from Hugging Face,
   [`zycliao/senc-training-data`](https://huggingface.co/datasets/zycliao/senc-training-data) (garments, VTO body
   motions, data splits, validation ground truth).
2. **SMPL**: `SMPL_FEMALE.pkl` (training) and `SMPL_NEUTRAL.pkl` (validation) from the
   [SMPL website](https://smpl.is.tue.mpg.de/). Save them as chumpy-free pickles.
3. **Benchmark sequences**: `validation_sequences/pose_sequences/{01_01,07_02,104_54,55_27,05_08}.pkl` from the HOOD
   validation bundle.

```
$HOOD_DATA/
├── aux_data/
│   ├── garments_dict.pkl  smpl_aux.pkl
│   ├── smpl/              # SMPL_FEMALE.pkl, SMPL_NEUTRAL.pkl
│   └── datasplits/        # train.csv, val_sim.csv
├── vto_dataset/smpl_parameters/       # body motions
├── neural_cloth/simulation_hood_full/ # validation ground truth
├── validation_sequences/pose_sequences/
├── trained_models/                    # put epic.pth here
└── experiments/                       # training runs (created automatically)
```

```bash
export HOOD_DATA=/path/to/hood_data
export NC_DIR=$HOOD_DATA/neural_cloth
```

## 3. Inference

```bash
python tools/run_inference.py --checkpoint trained_models/epic.pth --garment longskirt \
    --sequence $HOOD_DATA/validation_sequences/pose_sequences/01_01.pkl --n-steps 718 --wind 0 0 0
```

This writes `$HOOD_DATA/inference/epic_stage2/<name>_{cloth,body}.{obj,pc2}`, which can be played back in Blender.

With `--bare` (no loss terms), a T-shirt with 4.4k vertices takes about 21 ms per frame (about 49 fps) on one
NVIDIA RTX PRO 6000; `--no-fast` selects the original roll-out code path (about 32 ms per frame), which gives the
same result up to the run-to-run noise of the GPU.
Pretrained weights (`epic.pth`, stage-2 70k checkpoint) are available on the
[Releases](https://github.com/swang3081/EPIC/releases) page.

## 4. Training

**Stage 1**: physical energies only (120k iterations):

```bash
python train_epic.py config=epic_stage1 experiment.max_iter=120000
```

**Stage 2**: EPIC, $w E_M$ + iBPTT (70k iterations). Set `experiment.checkpoint_path` in `configs/epic_stage2.yaml` to
your stage-1 checkpoint (relative to `$HOOD_DATA`; the YAML value takes precedence over the command line), then run:

```bash
python train_epic.py config=epic_stage2 experiment.max_iter=70000
```

The `ibptt:` block of the config holds the paper's hyper-parameters: onset buffer of 32 gradient-free roll-outs ×
128 frames refreshed every 1000 iterations, start m = 5 frames before an onset, one inserted roll-out every N = 10
iterations with K ≤ 20 steps, G = 5 early sources while ≤ P = 100 pairs, truncation T = 10, λ = 0.0917. Each key can be
overridden on the command line, e.g. `ibptt.N=20`. Logs go to `<run dir>/ibptt_log.jsonl` and TensorBoard
(`ibptt/*`). A stage-2 run takes about 12 h on one RTX PRO 6000.

- **Ablation without iBPTT:** `python train_epic.py config=em_stage2 experiment.max_iter=70000`.
- **Calibrating λ** for a new setup: run a few hundred iterations from an $E_M$ stage-2 checkpoint with
  `ibptt.calib=true ibptt.lam=0`. Then set λ = median ‖g_main‖ / median ‖g_b‖ from `ibptt_log.jsonl`.

## 5. Evaluation

```bash
# self-intersection metrics on SENC's four held-out sequences (per-frame CSV + summary JSON)
python tools/eval_selfcol.py --config epic_stage2 --checkpoint trained_models/epic.pth --name epic \
    --garments tshirt longskirt dress [--cgal-bin /path/to/cgal-intersection-check]

# tangle events (runs of > 20 intersecting pairs) on the long skirt
python tools/tangle_events.py "EPIC=epic"

# distance to simulated ground truth on the validation set
python tools/val_checkpoint.py config=epic_stage2 ckpt=trained_models/epic.pth
```

`eval_selfcol.py` reports, per garment and sequence:
- the intersecting non-adjacent triangle pairs per frame and the % of frames with any pair (CGAL and/or the GPU detector);
- SENC's $\mathcal{L}$ with %(0.1) / %(0.01), if its native module is installed.

The paper averages three roll-outs per checkpoint over the 50k–70k checkpoints.

## Citation

```bibtex
@article{wang2026epic,
  title   = {{EPIC}: Robust Self-Intersection Handling via Early Prevention in Neural Cloth Simulation},
  author  = {Wang, Sinan and Liao, Zhouyingcheng and He, Jinjin and Sun, Yuchen and Chen, Duowen and
             Yu, Jihun and Komura, Taku and Zhu, Bo},
  journal = {arXiv preprint arXiv:2612.16189},
  year    = {2026}
}
```

Please also cite SENC and HOOD, on which this code is built:

```bibtex
@inproceedings{liao2024senc,
  title     = {{SENC}: Handling Self-collision in Neural Cloth Simulation},
  author    = {Liao, Zhouyingcheng and Wang, Sinan and Komura, Taku},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2024}
}
@inproceedings{grigorev2023hood,
  title     = {{HOOD}: Hierarchical Graphs for Generalized Modelling of Clothing Dynamics},
  author    = {Grigorev, Artur and Black, Michael J. and Hilliges, Otmar},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2023}
}
```

## Acknowledgements

This code builds on [SENC](https://github.com/zycliao/senc-codes) and [HOOD](https://github.com/dolorousrtur/hood).
The Minkowski penalty follows [Mesh Untangling](https://github.com/Simulation-Intelligence/Mesh-Untangling)
(Minarčík et al., *Untangling Surfaces via Shape and Mesh Repulsion*, TOG 2026). We thank the authors for releasing
their code and data.

## License

[MIT License](LICENSE). The repository includes code from SENC and HOOD (both MIT). SENC's optional
self-intersection module depends on `igl.copyleft.cgal`, which is backed by GPL-licensed [CGAL](https://www.cgal.org/).
The SMPL body model and the datasets are distributed under their own licenses.
