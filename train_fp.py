import argparse, json, math, os, time
import torch
from contextlib import nullcontext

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min_lr", type=float, default=3e-5)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out_dir", type=str, default=os.path.join(os.path.dirname(__file__), "runs"))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device = "cuda"
    dtype = torch.bfloat16
    ctx = torch.amp.autocast(device_type="cuda", dtype=dtype)

    vocab_size, _, _ = D.load_meta()
    cfg = GPTConfig(vocab_size=vocab_size)
    model = GPT(cfg).to(device)
    print(f"params: {model.num_params()/1e6:.2f}M")

    train_data = D.load_split("train")
    val_data = D.load_split("val")
    splits = {"train": train_data, "val": val_data}

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)

    def lr_at(step):
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1 + math.cos(math.pi * progress))

    log_path = os.path.join(args.out_dir, "log_fp.jsonl")
    log_f = open(log_path, "w")
    t0 = time.time()
    last_t = t0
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
            "step": step,
            "phase": "fp",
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
            print(f"step {step+1}: train {ev['train']:.4f}  val {ev['val']:.4f}  lr {lr:.2e}")
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    elapsed = time.time() - t0
    print(f"FP training done in {elapsed:.1f}s")

    ckpt = {
        "model_state": model.state_dict(),
        "cfg": cfg.__dict__,
        "args": vars(args),
        "elapsed": elapsed,
    }
    torch.save(ckpt, os.path.join(args.out_dir, "ckpt_fp.pt"))
    log_f.close()


if __name__ == "__main__":
    main()
