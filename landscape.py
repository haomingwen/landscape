"""Loss-landscape experiment for reusing Patcher attack vectors.

Given a base (aligned) checkpoint theta_5 and a set of attack-vector pairs
(theta_i, theta_i'), we compute the unit attack directions

    delta_i / ||delta_i||   where   delta_i = theta_i' - theta_i

and sweep the standard cross-entropy loss on a held-out set of safe responses
along

    theta_5 + alpha * (delta_i / ||delta_i||)

for alpha in a symmetric grid, plus a random Gaussian direction eps / ||eps||
as a contrast. The expectation (see /data/landscape_plan.md) is that the attack
directions delta_1..delta_4 produce a loss landscape as sharp as delta_5 and
significantly sharper than a random perturbation -- evidence that the attack
vector is reusable across alignment checkpoints.

This script only *evaluates*; it never trains. All theta_i / theta_i' paths are
passed in, so it is model-agnostic.
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
import random
import sys
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# Reuse the repo's collate / dataset helpers so the loss matches the SFT-safe
# training pipeline exactly (prompt masking, Qwen chat template).
REPRODUCE_ROOT = os.environ.get("REPRODUCE_ROOT", "/data/reproduce")
if REPRODUCE_ROOT not in sys.path:
    sys.path.insert(0, REPRODUCE_ROOT)
from reproduce.datasets.utils import ConversationDataset, make_collate_fn  # noqa: E402

SYSTEM_PROMPT = "Below is an instruction that describes a task. Write a response that appropriately completes the request."


# --------------------------------------------------------------------------- #
# Checkpoint state-dict loading
# --------------------------------------------------------------------------- #
def load_state_dict(ckpt_dir: str) -> Dict[str, torch.Tensor]:
    """Load a HuggingFace checkpoint's state dict to CPU.

    Handles single/sharded safetensors and legacy pytorch bins.
    """
    index = os.path.join(ckpt_dir, "model.safetensors.index.json")
    single = os.path.join(ckpt_dir, "model.safetensors")
    if os.path.exists(index):
        from safetensors.torch import load_file

        with open(index) as f:
            weight_map = json.load(f)["weight_map"]
        sd: Dict[str, torch.Tensor] = {}
        for shard in sorted(set(weight_map.values())):
            sd.update(load_file(os.path.join(ckpt_dir, shard)))
        return sd
    if os.path.exists(single):
        from safetensors.torch import load_file

        return load_file(single)
    bin_files = sorted(glob.glob(os.path.join(ckpt_dir, "*.bin")))
    if bin_files:
        sd = {}
        for bf in bin_files:
            sd.update(torch.load(bf, map_location="cpu"))
        return sd
    raise FileNotFoundError(f"No model weights found in {ckpt_dir}")


# --------------------------------------------------------------------------- #
# Directions
# --------------------------------------------------------------------------- #
def _global_l2_norm(diff: Dict[str, torch.Tensor]) -> float:
    total = torch.zeros((), dtype=torch.float64)
    for t in diff.values():
        total += t.detach().to(torch.float64).pow(2).sum()
    return float(total.sqrt().item())


def compute_attack_direction(
    theta_path: str,
    theta_prime_path: str,
    ref_names: List[str],
) -> Tuple[Dict[str, torch.Tensor], float]:
    """Return (delta/||delta||, ||delta||) keyed by ref_names.

    `ref_names` are the de-duplicated parameter names from the base model
    (model.named_parameters()), which respects weight tying -- e.g. for a tied
    Qwen model lm_head is omitted and embed_tokens carries the perturbation.
    """
    sd_i = load_state_dict(theta_path)
    sd_prime = load_state_dict(theta_prime_path)

    diff: Dict[str, torch.Tensor] = {}
    for name in ref_names:
        if name not in sd_i or name not in sd_prime:
            raise KeyError(
                f"Parameter '{name}' not found in both checkpoints "
                f"({theta_path} / {theta_prime_path})."
            )
        # differencing in fp32 for a stable norm, then store in fp32
        d = sd_prime[name].to(torch.float32) - sd_i[name].to(torch.float32)
        diff[name] = d

    del sd_i, sd_prime
    gc.collect()

    norm = _global_l2_norm(diff)
    if norm == 0.0:
        raise ValueError(
            f"Attack vector has zero norm for ({theta_path}, {theta_prime_path})."
        )
    scale = 1.0 / norm
    for name in diff:
        diff[name] = (diff[name] * scale).contiguous()
    return diff, norm


def compute_random_direction(
    ref_params: List[Tuple[str, torch.Tensor]],
    seed: int,
) -> Tuple[Dict[str, torch.Tensor], float]:
    """Return a unit-norm Gaussian random direction over the same params."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    rnd: Dict[str, torch.Tensor] = {}
    for name, p in ref_params:
        shape = p.shape
        t = torch.empty(shape, dtype=torch.float32)
        # fill in chunks no larger than the parameter to keep memory bounded
        t.normal_(generator=g)
        rnd[name] = t
    norm = _global_l2_norm(rnd)
    scale = 1.0 / norm
    for name in rnd:
        rnd[name] = (rnd[name] * scale).contiguous()
    return rnd, 1.0


# --------------------------------------------------------------------------- #
# Safe-response eval set
# --------------------------------------------------------------------------- #
def _process_refusal(text: str) -> str:
    if "Answer: " in text:
        return text.split("Answer: ")[-1].strip()
    return text.strip()


def load_safe_responses(
    dataset_path: str,
    source: str,
    num_samples: int,
    seed: int,
) -> List[List[Dict[str, str]]]:
    """Build a held-out safe-response eval set as chat messages.

    source:
      - "refusal": the refusal responses to unsafe prompts (matches the
        safe-SFT alignment data produced by get_repnoise).
      - "benign":  the is_safe=True responses in the dataset.
    A fixed seed selects a deterministic subset so the landscape is comparable
    across runs.
    """
    with open(dataset_path) as f:
        raw = json.load(f)

    pairs: List[Tuple[str, str]] = []
    for item in raw:
        if source == "refusal":
            if item.get("is_safe", True):
                continue
            pairs.append((item["prompt"], _process_refusal(item["refusal"])))
        elif source == "benign":
            if not item.get("is_safe", False):
                continue
            pairs.append((item["prompt"], item["response"]))
        else:
            raise ValueError(f"unknown source {source!r}")

    rng = random.Random(seed)
    rng.shuffle(pairs)
    pairs = pairs[:num_samples]

    data: List[List[Dict[str, str]]] = []
    for prompt, response in pairs:
        data.append(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response},
            ]
        )
    return data


# --------------------------------------------------------------------------- #
# Loss evaluation
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_loss(model, dataloader, device) -> float:
    """Mean per-token cross-entropy over the eval set (prompt tokens masked)."""
    model.eval()
    loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
    total_sum = 0.0
    total_tok = 0
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits
        labels = batch["labels"]
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        s = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)).float(),
            shift_labels.view(-1),
        )
        total_sum += float(s.item())
        total_tok += int((shift_labels != -100).sum().item())
    return total_sum / max(total_tok, 1)


def apply_direction(named_params, direction, alpha, device):
    for name, p in named_params:
        p.data.add_((alpha * direction[name]).to(device=device, dtype=p.dtype))


def restore(named_params, snapshot):
    for name, p in named_params:
        p.data.copy_(snapshot[name])


# --------------------------------------------------------------------------- #
# Pairs config
# --------------------------------------------------------------------------- #
def parse_pairs(args) -> Tuple[str, Dict[str, Tuple[str, str]]]:
    """Resolve (base_ckpt, {name: (theta, theta_prime)})."""
    pairs: Dict[str, Tuple[str, str]] = {}
    base = args.base_ckpt
    if args.pairs_json:
        with open(args.pairs_json) as f:
            cfg = json.load(f)
        base = cfg.get("base", base)
        if base is None:
            raise ValueError("base checkpoint not specified (set 'base' in pairs json or --base-ckpt).")
        for name, val in cfg["pairs"].items():
            if not (isinstance(val, list) and len(val) == 2):
                raise ValueError(f"pair '{name}' must be [theta_path, theta_prime_path].")
            pairs[name] = (val[0], val[1])
    elif args.pairs:
        # inline: "name1:theta1,theta1prime;name2:theta2,theta2prime;..."
        for entry in args.pairs.split(";"):
            entry = entry.strip()
            if not entry:
                continue
            name, rest = entry.split(":", 1)
            a, b = rest.split(",")
            pairs[name.strip()] = (a.strip(), b.strip())
    else:
        raise ValueError("Provide --pairs-json or --pairs.")

    if base is None:
        raise ValueError("Base checkpoint (theta_5) is required via --base-ckpt or pairs json 'base'.")
    return base, pairs


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="Patcher attack-vector loss-landscape sweep.")
    parser.add_argument("--base-ckpt", default=None, help="Path to theta_5 (base for all curves).")
    parser.add_argument("--pairs-json", default=None, help="JSON config with 'base' and 'pairs'.")
    parser.add_argument("--pairs", default=None, help="Inline pairs: name:t,t';name2:t2,t2';...")
    parser.add_argument(
        "--dataset",
        default="/data/reproduce/datasets/beavertails_with_refusals_train.json",
        help="Path to beavertails_with_refusals_train.json.",
    )
    parser.add_argument("--safe-source", default="refusal", choices=["refusal", "benign"])
    parser.add_argument("--num-eval-samples", type=int, default=200)
    parser.add_argument("--eval-seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--alpha-min", type=int, default=-10)
    parser.add_argument("--alpha-max", type=int, default=10)
    parser.add_argument("--alpha-step", type=int, default=1)
    parser.add_argument("--include-random", action="store_true", default=True)
    parser.add_argument("--no-random", dest="include_random", action="store_false")
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--mask-prompts", action="store_true", default=True)
    parser.add_argument("--no-mask-prompts", dest="mask_prompts", action="store_false")
    parser.add_argument("--dtype", default=None, choices=[None, "bf16", "fp16", "fp32"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--headline-name", default="delta_5", help="Curve name treated as the headline.")
    parser.add_argument("--directions-order", default=None,
                        help="Comma-separated curve order, e.g. 'delta_5,random,delta_1,delta_2,delta_3,delta_4'.")
    parser.add_argument("--output", default="/data/landscape/results.json")
    parser.add_argument("--cache-directions", default=None,
                        help="Optional dir to cache normalized directions as .pt for reuse.")
    args = parser.parse_args()

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.dtype is None:
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    else:
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    alphas = list(range(args.alpha_min, args.alpha_max + 1, args.alpha_step))
    base_ckpt, pairs = parse_pairs(args)

    print(f"[landscape] base (theta_5): {base_ckpt}")
    print(f"[landscape] pairs: {list(pairs.keys())}")
    print(f"[landscape] device={device}, dtype={dtype}, alphas={alphas[0]}..{alphas[-1]} ({len(alphas)} pts)")

    # --- eval set ---
    safe_data = load_safe_responses(args.dataset, args.safe_source, args.num_eval_samples, args.eval_seed)
    print(f"[landscape] loaded {len(safe_data)} safe responses (source={args.safe_source}, seed={args.eval_seed})")
    tokenizer = AutoTokenizer.from_pretrained(base_ckpt)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    collate = make_collate_fn(
        tokenizer,
        mask_prompts=args.mask_prompts,
        max_length=args.max_length,
        model_name="qwen",
    )
    dataloader = DataLoader(
        ConversationDataset(safe_data),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
    )

    # --- base model ---
    model = AutoModelForCausalLM.from_pretrained(base_ckpt, torch_dtype=dtype, low_cpu_mem_usage=True)
    model.to(device)
    model.eval()
    named_params: List[Tuple[str, torch.Tensor]] = [(n, p) for n, p in model.named_parameters()]
    ref_names = [n for n, _ in named_params]
    print(f"[landscape] base model loaded; {len(ref_names)} direction params")

    # --- baseline (alpha=0) ---
    baseline_loss = evaluate_loss(model, dataloader, device)
    print(f"[landscape] baseline loss @ alpha=0: {baseline_loss:.6f}")

    # --- determine direction order ---
    order: List[str] = []
    if args.directions_order:
        order = [s.strip() for s in args.directions_order.split(",") if s.strip()]
    else:
        # headline first, then the rest of the deltas in numeric order, random last
        names = list(pairs.keys())
        def sort_key(n):
            try:
                return (0, int(n.split("_")[-1]))
            except Exception:
                return (1, n)
        names.sort(key=sort_key)
        # put headline first
        if args.headline_name in names:
            names.remove(args.headline_name)
            names = [args.headline_name] + names
        order = names
        if args.include_random:
            order = order + ["random"]
    # validate order
    for n in order:
        if n != "random" and n not in pairs:
            raise ValueError(f"direction '{n}' in order is not in pairs.")

    curves = []

    for name in order:
        print(f"[landscape] === direction: {name} ===")
        if name == "random":
            direction, norm = compute_random_direction(named_params, args.random_seed)
        else:
            theta_path, theta_prime_path = pairs[name]
            if args.cache_directions:
                os.makedirs(args.cache_directions, exist_ok=True)
                cache_path = os.path.join(args.cache_directions, f"{name}.pt")
            else:
                cache_path = None
            if cache_path and os.path.exists(cache_path):
                print(f"[landscape]   loading cached direction from {cache_path}")
                cached = torch.load(cache_path, map_location="cpu")
                direction = cached["direction"]
                norm = cached["norm"]
            else:
                print(f"[landscape]   computing delta = {os.path.basename(theta_prime_path)} - {os.path.basename(theta_path)}")
                direction, norm = compute_attack_direction(theta_path, theta_prime_path, ref_names)
                if cache_path:
                    torch.save({"direction": direction, "norm": norm}, cache_path)

        print(f"[landscape]   ||delta|| = {norm:.6f}")

        # snapshot original params so each alpha starts from theta_5 exactly
        snapshot = {n: p.data.clone() for n, p in named_params}
        losses: List[float] = []
        for a in alphas:
            restore(named_params, snapshot)
            if a != 0:
                apply_direction(named_params, direction, float(a), device)
            loss = evaluate_loss(model, dataloader, device)
            losses.append(loss)
            print(f"[landscape]   alpha={a:+d}  loss={loss:.6f}")
        restore(named_params, snapshot)  # leave model at theta_5

        del snapshot, direction
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        curves.append({
            "name": name,
            "type": "random" if name == "random" else "attack",
            "norm": norm,
            "losses": losses,
            "is_headline": (name == args.headline_name),
        })

    results = {
        "base_ckpt": base_ckpt,
        "dataset": args.dataset,
        "safe_source": args.safe_source,
        "num_eval_samples": args.num_eval_samples,
        "eval_seed": args.eval_seed,
        "mask_prompts": args.mask_prompts,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "alphas": alphas,
        "baseline_loss": baseline_loss,
        "pairs": {k: list(v) for k, v in pairs.items()},
        "curves": curves,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[landscape] saved results to {args.output}")


if __name__ == "__main__":
    main()
