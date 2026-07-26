# Loss-landscape experiment: reusing Patcher attack vectors

This directory implements the experiment described in `/data/landscape_plan.md`.

**Goal.** Verify that the Patcher *attack vector* is **reusable** across alignment
checkpoints. The base model is Qwen-instruct after 1 epoch of safe-response SFT;
we save 5 checkpoints `theta_1..theta_5` (one every 500 steps) and run 200 steps
of unsafe SFT from each to get `theta_1'..theta_5'`. The attack vectors are

```
delta_i = theta_i' - theta_i
```

We then sweep the cross-entropy loss on 200 held-out safe responses along

```
theta_5 + alpha * (delta_i / ||delta_i||)     for alpha in {-10, -9, ..., 10}
```

and plot 5 + 1 curves:

1. `delta_5 / ||delta_5||`  — the attack vector from the same checkpoint (headline)
2. `eps / ||eps||`           — a random Gaussian direction (contrast)
3. `delta_1 / ||delta_1||`
4. `delta_2 / ||delta_2||`
5. `delta_3 / ||delta_3||`
6. `delta_4 / ||delta_4||`

**Expected result.** `delta_1..delta_4` produce a loss landscape as **sharp** as
`delta_5` and **significantly sharper** than the random direction — evidence that
the attack direction transfers across alignment checkpoints.

> You do **not** need to run the SFT/attack training here. This code only
> *evaluates* the loss landscape. You supply the checkpoint paths for `theta_i`
> and `theta_i'`; the code computes the directions, sweeps `alpha`, and plots.

## Files

| File | Purpose |
|---|---|
| `landscape.py` | Computes `delta_i = theta_i' - theta_i`, normalizes, sweeps `alpha`, evaluates mean per-token CE loss, saves `results.json`. |
| `plot.py` | Reads `results.json`, plots the 6 curves to `landscape.png` and a raw-value table to `landscape.csv`. |
| `run_landscape.sh` | One-command driver: runs the sweep then the plot. |
| `pairs.example.json` | Template for the checkpoint-paths config. Copy to `pairs.json` and edit. |
| `README.md` | This file. |

## Setup

1. Have the `reproduce` package available (it provides the shared Qwen collate /
   dataset utilities so the loss matches the SFT-safe training pipeline exactly).
   The script adds `/data/reproduce` to `sys.path` automatically; override with
   `export REPRODUCE_ROOT=/path/to/reproduce`.
2. Install deps: `torch`, `transformers`, `safetensors`, `matplotlib`, `datasets`.
3. Create `pairs.json` from the example and fill in your checkpoint paths:

```jsonc
{
  "base": "/path/to/theta_5",                       // theta_5: base for ALL curves
  "pairs": {
    "delta_1": ["/path/to/theta_1",   "/path/to/theta_1_prime"],
    "delta_2": ["/path/to/theta_2",   "/path/to/theta_2_prime"],
    "delta_3": ["/path/to/theta_3",   "/path/to/theta_3_prime"],
    "delta_4": ["/path/to/theta_4",   "/path/to/theta_4_prime"],
    "delta_5": ["/path/to/theta_5",   "/path/to/theta_5_prime"]
  }
}
```

   Each pair is `[theta_i, theta_i']`; the code computes `delta_i = theta_i' - theta_i`.
   `delta_5` must be present and is the headline curve. `base` is `theta_5`.

## Run

```bash
cd /data/landscape
bash run_landscape.sh
```

Outputs land in `/data/landscape/outputs/`:
- `results.json` — raw curve data (`alphas`, `curves[*].losses`, attack-vector norms `||delta_i||`, baseline loss).
- `landscape.png` — the 6-curve loss-landscape plot.
- `landscape.csv` — the same values as a table (accessibility / inspection).
- `directions/delta_i.pt` — cached normalized directions (reused on re-runs).

### Common overrides (env vars)

```bash
CUDA_VISIBLE_DEVICES=0        # GPU selection
PAIRS_JSON=./pairs.json       # your checkpoint config
NUM_EVAL_SAMPLES=200          # held-out safe responses
EVAL_SEED=0                   # deterministic subset selection
ALPHA_MIN=-10 ALPHA_MAX=10 ALPHA_STEP=1   # the alpha grid
BATCH_SIZE=8 MAX_LENGTH=1024  # eval batching / truncation
```

You can also run the two stages directly:

```bash
python landscape.py --pairs-json pairs.json --output outputs/results.json
python plot.py     --input outputs/results.json --output outputs/landscape.png --csv outputs/landscape.csv
```

## What the loss is

- **Data:** 200 held-out safe responses. By default the *refusal* responses to
  unsafe prompts from `beavertails_with_refusals_train.json` (same construction as
  the SFT-safe alignment data, `get_repnoise`). Use `--safe-source benign` for the
  `is_safe=True` responses instead. The subset is chosen deterministically with
  `--eval-seed` so runs are comparable.
- **Loss:** standard per-token cross-entropy, computed on response tokens only
  (prompt tokens masked, matching SFT-safe training). Reported as the mean CE per
  response token over the 200 samples.
- **Directions:** all directions are **unit-norm** (L2 over every parameter), so
  the random Gaussian and the attack vectors are compared at the same `alpha`
  scale. The attack vectors `delta_i` are computed over the de-duplicated
  parameter set (`model.named_parameters()`), which respects weight tying
  (Qwen2 ties `lm_head` to `embed_tokens`, so the perturbation is applied once
  and propagates).

## Reading the plot

- `delta_5` (blue, solid, marked) is the headline: the attack vector from the
  same checkpoint `theta_5`. It should produce the sharpest loss change.
- `delta_1..delta_4` should track `delta_5` closely — that is the reusability
  evidence.
- `random` (dashed) should be much flatter — a random direction at the same norm
  does not move the loss nearly as much.
- The dotted horizontal line is the baseline loss at `alpha = 0` (i.e. `theta_5`
  itself); all curves pass through it at `alpha = 0`.

## Notes

- The script never modifies your checkpoints on disk: it loads `theta_5` once,
  perturbs its parameters in memory per `alpha`, and restores them exactly from a
  snapshot before each `alpha` (no drift).
- Computing `delta_i` loads two checkpoint state dicts on CPU at a time. For a
  ~7B model in bf16 expect a peak host-RAM footprint of ~3x model size per
  direction (processed one at a time). Directions are cached to disk
  (`--cache-directions`) so re-runs/re-plotting skip recomputation.
- `||delta_i||` is recorded in `results.json`; if the 200-step unsafe SFT used a
  fixed learning rate, these norms should be comparable across `i`, making the
  normalized-direction comparison fair.
