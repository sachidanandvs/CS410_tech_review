import argparse, json, math, os, time
import torch

from model import GPT, GPTConfig
import data as D


def estimate_loss(model, splits, block_size, batch_size, device, ctx, eval_iters=50):
    model.eval()
    out = {}
    for name, split in splits.items():
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = D.get_batch(split, block_size, batch_size, device)
            with ctx:
                _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def build_qat_quantizer(scheme: str, group_size: int):
    """Return a torchao QAT quantizer object for the chosen scheme."""
    if scheme == "int8":
        # int8 dynamic activations + int8 per-channel weights
        from torchao.quantization.qat import (
            IntxFakeQuantizeConfig,
            QATConfig,
        )
        from torchao.quantization import quantize_
        act_cfg = IntxFakeQuantizeConfig(torch.int8, "per_token", is_symmetric=False)
        w_cfg = IntxFakeQuantizeConfig(torch.int8, group_size=group_size)
        qcfg = QATConfig(activation_config=act_cfg, weight_config=w_cfg, step="prepare")
        return ("api", qcfg)
    elif scheme == "int4":
        from torchao.quantization.qat import (
            IntxFakeQuantizeConfig,
            QATConfig,
        )
        # Match the deployment kernel (tinygemm v1, ZeroPointDomain.FLOAT):
        # asymmetric per-group affine quant. Symmetric fake-quant was the main
        # reason QAT-int4 ended up worse than PTQ-int4 — train-time and
        # convert-time codecs disagreed.
        w_cfg = IntxFakeQuantizeConfig(
            torch.int4, group_size=group_size, is_symmetric=False
        )
        qcfg = QATConfig(weight_config=w_cfg, step="prepare")
        return ("api", qcfg)
    else:
        raise ValueError(scheme)


def apply_qat_prepare(model, scheme, group_size):
    """Insert fake-quant modules in-place. Returns nothing; model is modified."""
    from torchao.quantization import quantize_
    kind, cfg = build_qat_quantizer(scheme, group_size)
    # Skip the lm_head/tok_emb tied weights — quantizing the output projection
    # often hurts disproportionately; leave it FP for both schemes.
    def filter_fn(mod, fqn):
        return isinstance(mod, torch.nn.Linear) and "lm_head" not in fqn
    quantize_(model, cfg, filter_fn=filter_fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", choices=["int8", "int4"], required=True)
    ap.add_argument("--group_size", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min_lr", type=float, default=1e-6)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out_dir", type=str, default=os.path.join(os.path.dirname(__file__), "runs"))
    ap.add_argument(
        "--fp_ckpt",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "runs", "ckpt_fp.pt"),
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device = "cuda"
    dtype = torch.bfloat16
    ctx = torch.amp.autocast(device_type="cuda", dtype=dtype)

    ckpt = torch.load(args.fp_ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["cfg"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    print(f"loaded FP ckpt; params: {model.num_params()/1e6:.2f}M")

    # Measure val loss BEFORE QAT insertion (sanity ≈ FP baseline final)
    train_data = D.load_split("train")
    val_data = D.load_split("val")
    splits = {"train": train_data, "val": val_data}
    pre_eval = estimate_loss(model, splits, cfg.block_size, args.batch_size, device, ctx)
    print(f"pre-QAT val loss: {pre_eval['val']:.4f}")

    # Insert fake-quant
    apply_qat_prepare(model, args.scheme, args.group_size)
    model = model.to(device)
    print(f"QAT inserted ({args.scheme}, group_size={args.group_size})")

    # Measure val loss right after insertion (the "shock")
    post_eval = estimate_loss(model, splits, cfg.block_size, args.batch_size, device, ctx)
    print(f"post-insertion val loss (shock): {post_eval['val']:.4f}")

    optim = torch.optim.AdamW(
        model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
    )

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))

    log_path = os.path.join(args.out_dir, f"log_qat_{args.scheme}.jsonl")
    log_f = open(log_path, "w")
    # Record the pre/post insertion measurements as step=-1 / step=0 markers
    log_f.write(json.dumps({
        "step": -1, "phase": f"qat_{args.scheme}",
        "marker": "pre_insertion", "val_loss": pre_eval["val"],
        "train_loss_eval": pre_eval["train"],
    }) + "\n")
    log_f.write(json.dumps({
        "step": 0, "phase": f"qat_{args.scheme}",
        "marker": "post_insertion", "val_loss": post_eval["val"],
        "train_loss_eval": post_eval["train"],
    }) + "\n")

    t0 = time.time()
    last_t = t0
    best_val = float("inf")
    best_state = None
    best_step = -1
    for step in range(args.steps):
        lr = lr_at(step)
        for g in optim.param_groups:
            g["lr"] = lr

        x, y = D.get_batch(train_data, cfg.block_size, args.batch_size, device)
        with ctx:
            _, loss = model(x, y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        optim.step()

        now = time.time()
        rec = {
            "step": step + 1,
            "phase": f"qat_{args.scheme}",
            "train_loss": loss.item(),
            "lr": lr,
            "grad_norm": gn,
            "step_time": now - last_t,
        }
        last_t = now
        if (step + 1) % args.eval_every == 0 or step == args.steps - 1:
            ev = estimate_loss(model, splits, cfg.block_size, args.batch_size, device, ctx)
            rec["val_loss"] = ev["val"]
            rec["train_loss_eval"] = ev["train"]
            if ev["val"] < best_val:
                best_val = ev["val"]
                best_step = step + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                rec["best"] = True
            print(f"[{args.scheme}] step {step+1}: train {ev['train']:.4f}  val {ev['val']:.4f}"
                  f"  (best {best_val:.4f} @ {best_step})")
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    elapsed = time.time() - t0
    print(f"QAT ({args.scheme}) fine-tune done in {elapsed:.1f}s")

    # Save the BEST (by val loss) prepared fake-quant state, not the last —
    # short QAT fine-tunes overshoot otherwise. eval.py does the int convert.
    save_state = best_state if best_state is not None else model.state_dict()
    print(f"saving best ckpt: val {best_val:.4f} @ step {best_step}")
    torch.save({
        "model_state": save_state,
        "cfg": cfg.__dict__,
        "args": vars(args),
        "scheme": args.scheme,
        "group_size": args.group_size,
        "pre_insertion_val": pre_eval["val"],
        "post_insertion_val": post_eval["val"],
        "best_val": best_val,
        "best_step": best_step,
        "elapsed": elapsed,
    }, os.path.join(args.out_dir, f"ckpt_qat_{args.scheme}.pt"))
    log_f.close()


if __name__ == "__main__":
    main()
