# MeshFlow retraining: our own training code, flexible input resolution (plan; design only)

Fahad Qaseem Khawar, 10 Dec 2026. For Prof. Zhong's decision of 7 Dec: MeshFlow retraining with our own training code
and a flexible input resolution (`docs/decisions.md`). **Nothing has been trained or run for this plan.**

Sources:
- the public repo `third_party/meshflow` (facebookresearch/meshflow @ 55f56f6) and the checkpoint
  `ckpt/meshflow/meshflow`;
- the CVPR 2026 supplementary, Section A, page 1 (`docs/papers/`, not in git);
- arXiv:2606.04621v2 for the loss equations (quoted in `docs/methods.md` §8);
- our L40S measurement in `docs/results/2026-12-06_grid_setup.md`.

What the released checkpoint is and is not: `docs/meshflow_public_vs_paper.md`.

## Summary

- **What exists.** The public repo has the whole model, the mesh preprocessing, the mesh extraction and the sampler.
  It has **no training code, no losses, no data pipeline and no training data**. The released DiT (895.6M parameters)
  is not the paper's (427M).
- **The released model ties three things to one number, N = 4,096:** the input resolution, the number of tokens and
  the most output vertices. **N is a config value, not a weight shape.** There are no absolute position embeddings,
  RoPE runs on voxel indices, and the token-merge ratio is 1. So the same weights load at any N, and only two lines of
  code fix N (section 4.1).
- **Flexible resolution needs four things:**
  1. batches of variable N;
  2. a finer RoPE grid for large N;
  3. the vertex-count condition (in the code, not trained);
  4. for 20K and more, token merging (in the code, not in the checkpoint).
- **Training from scratch as in the paper is out of reach:** about 17,700 H100-hours on about 600K proprietary meshes,
  or about 48,000 L40S-hours. **Plan:** fine-tune the released weights on ShapeNet with our own training code, in
  stages, each with a go/no-go check.
- **GPU time on one L40S (estimate, to be calibrated by a 100-step timing job).** Seconds per training sample:

  | tokens | VAE | DiT |
  |---|---|---|
  | 4K | 0.13 | 0.23 |
  | 10K | 0.50 | 0.81 |
  | 20K | 1.6 | 2.5 |

  Stages S0-S3 (4K and 10K) take about 120 GPU-hours. Adding 20K+ (S4) brings it to about 250-300 GPU-hours, roughly
  3-4 days on 4 L40S.
- **First step (about 1 GPU-hour, no training):** run the released weights at 10K and 20K tokens on set B. This shows
  how far N extrapolates without any retraining.

## 1. The public repo: what it has, what is missing

| component | in the repo? | where | use for training |
|---|---|---|---|
| MeshVAE: encoder 8 layers + decoder 8 layers, width 1024; heads for mask, vertex, normal and a 32-dim adjacency embedding | yes | `meshflow/models/meshflow_vae.py:341-757` | reuse |
| KL posterior with `.kl()` | yes | `meshflow_vae.py:270-305` | reuse for L_kl |
| Token merge / split (`downsample_ratio`, `upsample_ratio`) | code yes; ratio 1 in the checkpoint | `meshflow_vae.py:363`, `:466` | 20K+ (section 4.2 B) |
| DiT: 16 blocks, width 1536, AdaLN-Zero, 3D RoPE on voxel indices, long skips, optional image cross-attention | yes | `meshflow/models/meshflow_dit.py:674-857`; RoPE `:92-197`; voxelisation `:19-36` | reuse |
| Vertex-count condition (`use_proj_cond_on_temb`, `cond_proj`) | code yes, weights no | `meshflow_dit.py:245-268`, `:697-729`; `meshflow/pipelines/meshflow_pipeline.py:332-352` | train it (section 4.4) |
| Mesh preprocessing (details below) | yes | `meshflow/utils/mesh.py:465-626` | reuse, with the two changes below |
| Mesh extraction (Algorithm 1 of the supplementary) | yes | `meshflow_vae.py:725-756`; `mesh.py:206-275` | validation |
| Flow-matching sampler: Euler, 28 steps, shift 3.0 | yes | `meshflow/pipelines/utils.py:131`; `meshflow_pipeline.py:355-397` | reuse; take the noise shape from N |
| Scripts: `inference_vae.py` (VAE reconstruction of meshes; handles a merge ratio), `inference_dit.py`, `evaluate.py` (Chamfer, Hausdorff), Gradio app | yes | repo root | the VAE reconstruction is our first check of data and losses |
| Training loops, optimiser, schedules, EMA | **no** | | write |
| Losses: VAE (Eq. 3-4), DiT (Eq. 5) | **no** (paper only) | | write |
| Dataset: filtering, caching, batching by size | **no** | | write |
| The z-y-x vertex sort that Supp. A describes | **no**; `build_topology` does not sort | | write (matters only for token merging) |
| Latent normalisation statistics | values only (mean 0.077544, std 1.596329; `config.yaml:35-36`) | | recompute after VAE changes |
| Point-cloud shape encoder of the paper's initial design (32,768 points → 2,048 tokens) | **no** | | only for option C |
| Training data (about 600K proprietary artist meshes) | **no** | | ShapeNet (section 3) |

The mesh preprocessing does the following:
- `Mesh.preprocess` merges duplicate vertices and drops degenerate and duplicate faces.
- `Mesh.normalize` scales to the unit bounding sphere.
- `Mesh.build_topology` pads to N with uniform surface samples. It also builds vertex normals, up to 50 neighbour
  points, the degree, and a dense N x N adjacency.
- For training it needs two changes: the z-y-x sort, and a sparse adjacency instead of the dense matrix.

Licence: FAIR Noncommercial Research License (`ckpt/meshflow/README.md:2`). Fine-tuned weights stay under it; check
before releasing any weights.

## 2. What training needs (paper, supplementary, code)

Quotes are from Supp. A unless marked.

| item | value | source |
|---|---|---|
| Data | "a proprietary dataset of approximately 600k high-quality 3D models from professional artists"; "normalized to the [−1, 1] unit space and pre-processed by merging duplicate and outlier vertices without any quantization"; "We excluded meshes with a maximum vertex degree exceeding 50"; "the most complex model in our unfiltered dataset contains up to 15k faces" | Supp. A |
| Vertex order and padding | "first sorted in z-y-x lexicographic order and then padded using points uniformly sampled from the mesh to the maximum vertex count" | Supp. A; the code pads (`mesh.py:554-575`) but does not sort |
| Vertex slots | 4,096 | `config.yaml:2`, `:15`, `:22` |
| VAE | 8 + 8 layers, width 1024, "233 million parameters"; "16 Fourier encoding frequency bands" (the released config has 12, `config.yaml:25`) | Supp. A |
| VAE loss | L = L_mask + L_v + L_n + L_adj + λ_kl L_kl. L_mask: BCE. L_v and L_n: MSE on the real vertices. L_adj = L_pos + λ_neg R_neg/pos L_neg on the spacetime distance of the adjacency embeddings, with threshold τ = 0.6. "λneg = 0.01", "λkl = 10−3" | arXiv Eq. 3-4; Supp. A |
| VAE schedule | AdamW, "learning rate of 5 × 10−4, complemented by a warmup strategy and a cosine annealing schedule", "batch size of 64 per GPU for 3 days using 32 H100 GPUs" | Supp. A |
| DiT | paper: "18 blocks and a 1024 hidden size, amounting to 427M parameters"; released: 16 blocks, width 1536, 895.6M | Supp. A; `config.yaml:51-52` |
| DiT condition | RoPE "in every Self-Attention module", on voxel indices at 32^3. In training these are the indices of the padded GT vertices; at inference, of the input points. Centre coordinates "yield better performance during training", but they are not available at inference ("a gap between the training and inference performance"), so the paper uses indices | Supp. A; arXiv §3.4 |
| DiT loss | conditional flow matching: x_t = (1 − t) x0 + t ε, target ε − x0, logit-normal t "during the final phase of training" | arXiv Eq. 5 |
| DiT schedule | "learning rate of 1 × 10−4 and trained the model for 10 days on 64 H100 GPUs with a batch size of 32 per GPU"; "Flash Attention", "BF16 mixed precision", "Exponential Moving Average (EMA)" | Supp. A |
| Vertex count | paper: concatenated with the time embedding. Released code: num_verts / num_latents through `cond_proj`, which has no trained weights | arXiv §3.4; `meshflow_pipeline.py:347` |
| Sampling | 28 Euler steps, scheduler shift 3.0 (`config.yaml:62-63`); the DiT takes t / 1000 (`pipelines/utils.py:209`) | code |

**The paper's compute** is 32 H100 x 3 days (VAE) + 64 H100 x 10 days (DiT) = 17,664 H100-hours. Scaled by the dense
bf16 peaks (989 vs 362 TFLOPS), that is about 48,000 L40S-hours. We fine-tune instead.

## 3. Data

**Sources:**
- **ShapeNetCore v2** (Prof. Zhong's dataset for the next experiments): 55 categories, about 51K models.
  - Use the official train/val/test split.
  - Our 20-30-view ShapeNet evaluation objects come only from the test split.
  - **Evaluation objects never enter training (Fahad, 10 Dec).** Every object we evaluate on (the ShapeNet Route A
    objects, any later evaluation object) goes in one exclusion list of ShapeNet IDs. The data loader drops those IDs
    from every split, even if the official split puts them in train or val, plus any mesh with the same geometry
    hash (ShapeNet has duplicates across IDs). A test checks the built training index against the list.
  - Objaverse is an option for more artist-like topology (licence per object).
- **Thingi10K stays out of training:** it is our test set.

**Cleaning:**
- `Mesh.preprocess`.
- Drop meshes with a vertex degree above 50.
- Drop meshes with more vertices than the largest bucket, or decimate them (see targets).

**First data step:** a histogram of vertex count and degree over cleaned ShapeNet, to see how many meshes fit 4K, 10K
and 20K. ShapeNet meshes are often triangle soups with internal parts. `preprocess` merges duplicate vertices but does
not remove internal parts, so the usable share is unknown until measured.

**Targets (a question for Prof. Zhong):**
- **(a) The meshes as modelled:** artist topology, closest to the released training data.
- **(b) Remeshed at a budget:** QEM decimation to 4K, 10K or 20K vertices, or anisotropic remeshing (HD-PEA once
  shared). This teaches MeshFlow our kind of mesh: adaptive and feature-aligned, at a requested size.
- **Default:** (a) for S2-S3; (b) as the experiment that matches "Anisotropic Triangle Splatting".

**Augmentation:**
- random rotation (`Mesh.rotate` exists) and scale jitter;
- for the DiT condition, positions taken from simulated clouds (noise, holes), to match our TSDF clouds (section 4.3).

**Storage:** keep the cleaned, sorted mesh (vertices + faces, about 0.5 MB). Compute the padded features in the data
loader at each bucket's N. Precomputed features would take about 12 MB per mesh at 20K, about 0.6 TB for 50K meshes.

## 4. Flexible input resolution: design

### 4.1 How the released model ties resolution together

- **N input points → N tokens.** Each point is voxelised at 32^3 and becomes the RoPE position of one token
  (`meshflow_pipeline.py:260-296`). The noise has shape (input_size = N, 64) (`:370`).
- **N tokens → at most N vertices.** The decoder's mask head keeps a token as a vertex (`meshflow_vae.py:739`).
- **How many tokens survive depends on how the points are spread:** about 250 vertices from clean GT samples, about 900
  from TSDF points, about 3,800 from our FPS pick (`docs/meshflow_public_vs_paper.md`).
- **N is not in the weights:**
  - no absolute position embedding (`use_pos_emb` is off);
  - RoPE on positions;
  - merge ratio 1, so the merge layer is Linear(1024, 1024) at any N;
  - attention through PyTorch SDPA, with memory linear in N.
- **Two lines fix N, and both can be overridden at import in our wrapper** (as the TS+ adapter does), with no edit to
  `third_party/`:
  - the encoder's assertion (`meshflow_vae.py:411`);
  - the sampler's noise shape (`meshflow_pipeline.py:370`).

### 4.2 Options

**A. Variable N, merge ratio 1 (keeps the coupling).**
- Buckets N ∈ {4,096; 10,240; 20,480}. All samples in a batch share N, so no attention masks are needed: the padding
  is real surface samples.
- Starts from the released weights.
- Attention cost grows as N^2: per sample, the DiT at 20K tokens costs about 10x what it costs at 4K (section 5).

**B. Token merging (ratio r = 2 or 4) for 20K+.**
- The VAE encodes N vertex slots into N/r latent tokens; this is Supp. C's "TokenMerge/Split", whose layers exist
  (`downsample_mlp`, `upsample_mlp`). The DiT then runs on N/r tokens: 20K vertex slots cost what 10K (r = 2) or 5K
  (r = 4) tokens cost.
- Needs the z-y-x (or Morton) sort, so that merged slots are neighbours.
- The merge and split layers are new, so the VAE must be retrained; initialise them from the ratio-1 weights. A merged
  token's RoPE position is the voxel of its slots' mean.

**C. Decouple the input points from the vertex slots** (the paper's initial design).
- A point encoder (Shape2VecSet-like) reads any number of input points (32K and up) through cross-attention. The N
  vertex slots get their own positions (for example FPS of the cloud).
- Input and mesh resolution become independent, which suits our dense 1M-point TSDF clouds.
- The paper says this design "requires prolonged training", so it is the most compute. Use it only if A and B hit the
  limit of the condition's resolution.

**Recommendation:** A for 4K and 10K (S2-S3), B for 20K+ (S4), C not now.

### 4.3 Resolution of the condition

- **The grid is coarse for large N.** One 32^3 cell is 3.2-4.8% of our objects' size (`docs/methods.md` §8). At 20K
  vertices the mean vertex spacing is about 1-2% of the object, so several vertices share one cell.
- **Finer grid for N ≥ 10K: 64^3.** Feed the indices divided by 2 (positions 0 to 31.5 in steps of 0.5), so the
  fine-tuning starts inside the range the released weights know.
  - The RoPE code takes float positions: `pos_axis.float() * inv_freq`, `meshflow_dit.py:135`.
  - This is position interpolation, as used to extend RoPE language models (Chen et al. 2023, arXiv:2306.15595).
- **Train/inference gap.** In training, the real vertices sit at their own cells. At inference, every token sits at an
  input-point cell.
  - Mitigation: in training, give each real vertex the position of a nearby sample from a simulated cloud (within one
    cell).
  - Measure the gap on validation clouds in S3.

### 4.4 Vertex budget

- Train the released code's vertex-count path: `use_proj_cond_on_temb: true`, with condition V / N
  (`meshflow_pipeline.py:347`).
- `cond_proj` is a plain Linear (`meshflow_dit.py:259`). Zero-initialise it in our wrapper, so fine-tuning starts from
  the released behaviour.
- At inference, request V and report |V_out − V| / V.

### 4.5 Our code (in `src/photo2mesh/mesh/meshflow_train/`; `third_party/` untouched)

- `data.py`:
  - clean, sort and cache meshes;
  - a loader that builds the padded features at the bucket's N, reusing `Mesh.build_topology` but with a sparse
    adjacency. A dense one would be 1.7 GB per sample at 20K in fp32.
- `losses.py`:
  - VAE Eq. 3-4. KL as a per-token mean, so its weight does not change with N. All positive pairs, plus sampled
    negative pairs at large N (4.2 x 10^8 pairs at 20K).
  - CFM loss, with t uniform first and logit-normal at the end.
- `train_vae.py`, `train_dit.py`:
  - bf16 autocast, AdamW, warm-up + cosine, EMA;
  - gradient checkpointing (the VAE already checkpoints in training: `meshflow_vae.py:427-434`, `:546-549`);
  - DDP over the GPUs of one job;
  - resumable checkpoints, for the Slurm time limits.
- `sample.py`: the noise shape from the input's N, vertex-count control, and our FPS pick generalised from 4,096 to N
  points.
- **Patches at import** (like the TS+ adapter): drop the encoder's fixed-N assertion; zero-initialise `cond_proj`.
- **Tests (pytest):**
  - loss values on toy meshes;
  - the released VAE must reconstruct held-out ShapeNet meshes with a low loss under our loss code (checks the data
    pipeline and the losses together);
  - overfit 1 and 16 meshes.

## 5. GPU time on an L40S (estimates)

**Method:**
- Training FLOPs per sample ≈ 4 x forward: forward, backward (2x) and the recompute of gradient checkpointing.
- Forward ≈ 2 x (per-token parameters) x N + 4 x (attention layers) x N^2 x width.
- Per-token parameters:
  - DiT 486M: 16 blocks of self-attention + MLP at width 1536, plus 7 skip layers. AdaLN and image cross-attention are
    excluded: they do not run per token, or not at all without an image.
  - VAE 233M.
- Assumed throughput: 100 TFLOPS in bf16 per L40S, 28% of the 362 TFLOPS dense bf16 peak.
- **Calibration point:** the released DiT in fp32 at 4,096 tokens takes 0.35 s per sampling step on our L40S (9.7 s for
  28 steps). That is about 16-18 TFLOPS, about 20% of the fp32 peak.
- **Before any long run,** a 100-step bf16 timing job replaces the assumed 100 TFLOPS.

| tokens N | DiT s / sample | VAE s / sample | DiT GPU-h per 100K samples | VAE GPU-h per 100K samples |
|---|---|---|---|---|
| 4,096 | 0.23 | 0.13 | 6 | 3 |
| 10,240 | 0.81 | 0.50 | 23 | 14 |
| 20,480 | 2.45 | 1.62 | 68 | 45 |
| 20,480 slots, merge r = 4 (DiT on 5,120 tokens) | 0.30 | 1.62 | 8 | 45 |

**Memory (46 GB per L40S):**
- **DiT:**
  - 20 bytes per parameter for fp32 weights, gradients, AdamW moments and EMA: 17.9 GB for 895.6M parameters.
  - The block inputs kept by checkpointing take about 0.2 GB per sample at 4K and 1 GB at 20K, plus one block's
    working memory.
  - So a batch of 16-32 should fit at 4K, and about 8 at 20K (to check in S1).
- **VAE:**
  - 4.7 GB of optimiser state.
  - The N x N adjacency logits are 1.7 GB per sample at 20K in fp32, hence sampled negative pairs.

**Stages:**

| stage | what | GPU time (estimate) | go / no-go check |
|---|---|---|---|
| S0 | released weights at 4K, 10K and 20K tokens on set B; inference only | about 1 GPU-h | vertex count, Chamfer, time vs N: does N extrapolate without training? |
| S1 | training code and tests; released VAE + our losses on ShapeNet val; overfit 1 and 16 meshes; 100-step timing | about 5 GPU-h | low losses with the released weights; overfit reaches about 0; measured s / sample |
| S2 | VAE fine-tune, N ∈ {4K, 10K}, about 300K samples | about 26 GPU-h | reconstruction on ShapeNet test at 10K as good as at 4K (Chamfer, edge precision and recall) |
| S3 | DiT fine-tune, N ∈ {4K, 10K}, vertex-count condition, about 600K samples | about 87 GPU-h | set B and ShapeNet test from our pipeline clouds: Chamfer, NC, F1 at the requested vertex count; compared with the released model at 4K |
| S4 | 20K+: VAE with token merging (r = 2 or 4), about 200K samples at 20K; DiT about 400K samples | about 90 + 33-90 GPU-h | as S3, at 20K |

**Totals:**
- S0-S3: about 120 GPU-hours (5 GPU-days). On 4 L40S at once, S3 takes about a day.
- With S4: about 250-300 GPU-hours.

**Caveats:**
- The sample counts are guesses: about 6 and 12 passes over 50K meshes. The validation curves decide, and the usable
  share of ShapeNet is not yet known (section 3).
- The Grid's 20 L40S are shared; all were busy on 10 Dec. The lab workstation arrives in January.

## 6. Risks

- **Data.** ShapeNet is about 51K messy meshes, against 600K curated artist meshes. Fine-tuning rather than training
  from scratch is the mitigation.
- **Edges at large N.** The 32-dim adjacency embedding must separate a vertex's few neighbours from up to 20K others.
  Measure edge precision and recall at 10K and 20K in S2. A wider adjacency head is the fallback, but it is a new head
  and means retraining the VAE.
- **Train/inference gap of the RoPE positions** (4.3).
- **Attention cost N^2** (4.2 B).
- **Queue time** on the Grid.
- **Licence** (section 1).

## 7. Questions for Prof. Zhong

1. **Targets:** the meshes as modelled, or remeshed at a budget (QEM, anisotropic, HD-PEA)? (section 3)
2. **Data:** ShapeNet only, or add Objaverse?
3. **Compute:** how many L40S at once and for how long, or wait for the lab workstation in January?
4. **Meaning of "flexible input resolution":** the number of input points tied to the vertex budget (options A, B), or
   reading the full dense cloud whatever the vertex budget (option C)?
