import argparse, copy, json, os, statistics, time
import numpy as np
import torch

from model import GPT, GPTConfig
import data as D


# ---------- helpers ----------
def estimate_loss(model, splits, block_size, batch_size, device, eval_iters=100):
    model.eval()
    out = {}
    with torch.no_grad():
        for name, split in splits.items():
            losses = torch.zeros(eval_iters)
            for k in range(eval_iters):
                x, y = D.get_batch(split, block_size, batch_size, device)
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                losses[k] = loss.item()
            out[name] = losses.mean().item()
    return out


def file_size_mb(path):
    return os.path.getsize(path) / (1024 * 1024)


def measure_tokens_per_sec(model, prompt_ids, n_new, device, n_runs=5):
    model.eval()
    times = []
    with torch.no_grad():
        # warmup
        _ = model.generate(prompt_ids, max_new_tokens=16)
        torch.cuda.synchronize()
        for _ in range(n_runs):
            torch.cuda.synchronize()
            t0 = time.time()
            _ = model.generate(prompt_ids, max_new_tokens=n_new)
            torch.cuda.synchronize()
            times.append(time.time() - t0)
    median = statistics.median(times)
    return n_new / median, times


def measure_batch_latency(model, block_size, batches, device):
    """Forward pass throughput at varying batch sizes (single forward, not autoregressive)."""
    model.eval()
    out = {}
    with torch.no_grad():
        for B in batches:
            x = torch.randint(0, 65, (B, block_size), device=device)
            # warmup
            _ = model(x)
            torch.cuda.synchronize()
            t0 = time.time()
            for _ in range(5):
                _ = model(x)
            torch.cuda.synchronize()
            elapsed = (time.time() - t0) / 5
            tokens = B * block_size
            out[B] = tokens / elapsed
    return out


def generate_sample(model, stoi, itos, prompt, n_new, device, temperature=0.8, top_k=200):
    model.eval()
    ids = torch.tensor([[stoi[c] for c in prompt]], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=n_new, temperature=temperature, top_k=top_k)
    return "".join(itos[int(i)] for i in out[0].tolist())


def first_linear_weight(model):
    """Return weight values (as fp32 numpy 1D) of the first MLP c_fc Linear.
    Handles torchao tensor subclasses by dequantizing back to fp."""
    for name, m in model.named_modules():
        if isinstance(m, torch.nn.Linear) and name.endswith("mlp.c_fc"):
            w = m.weight.detach()
            # torchao quantized tensors are subclasses; try dequantize first
            for attr in ("dequantize", "to_dense"):
                if hasattr(w, attr):
                    try:
                        w = getattr(w, attr)()
                        break
                    except Exception:
                        pass
            try:
                arr = w.float().cpu().reshape(-1).tolist()
            except Exception as e:
                print(f"  (skipping weight hist for {name}: {e})")
                return None, None
            import numpy as _np
            return name, _np.asarray(arr, dtype=_np.float32)
    return None, None


# ---------- model builders ----------
def build_fp_model(fp_ckpt_path, device):
    ckpt = torch.load(fp_ckpt_path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ckpt["cfg"])
    m = GPT(cfg)
    m.load_state_dict(ckpt["model_state"])
    return m.to(device), cfg


def _int4_cfg(group_size):
    """Build an int4 weight-only config that works in torchao 0.15 without
    fbgemm-gpu-genai. v1 tinygemm path + explicit ZeroPointDomain.FLOAT
    avoids the dtype guard mismatch."""
    from torchao.quantization import Int4WeightOnlyConfig
    from torchao.quantization.quant_primitives import ZeroPointDomain
    return Int4WeightOnlyConfig(
        group_size=group_size, version=1, zero_point_domain=ZeroPointDomain.FLOAT
    )


def apply_ptq(model, scheme, group_size):
    """Direct (post-training) quantization on FP weights — no fine-tune."""
    from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig
    def filt(mod, fqn):
        return isinstance(mod, torch.nn.Linear) and "lm_head" not in fqn
    if scheme == "int8":
        quantize_(model, Int8DynamicActivationInt8WeightConfig(), filter_fn=filt)
    elif scheme == "int4":
        # tinygemm v1 packs zero_point as bf16; weights must also be bf16
        # so the derived scale matches.
        model.bfloat16()
        quantize_(model, _int4_cfg(group_size), filter_fn=filt)
    else:
        raise ValueError(scheme)


def load_qat_and_convert(qat_ckpt_path, fp_ckpt_path, device):
    """Reconstruct the QAT-prepared model from its state_dict, then convert to real int."""
    from torchao.quantization.qat import IntxFakeQuantizeConfig, QATConfig
    from torchao.quantization import (
        quantize_, Int8DynamicActivationInt8WeightConfig, Int4WeightOnlyConfig,
    )
    qckpt = torch.load(qat_ckpt_path, map_location="cpu", weights_only=False)
    scheme = qckpt["scheme"]
    group_size = qckpt["group_size"]
    cfg = GPTConfig(**qckpt["cfg"])

    # 1. Build base model and load FP weights (so shapes are right for prepare insertion)
    m = GPT(cfg)
    fp_ckpt = torch.load(fp_ckpt_path, map_location="cpu", weights_only=False)
    m.load_state_dict(fp_ckpt["model_state"])
    m = m.to(device)

    # 2. Re-apply prepare to insert fake-quant modules
    def filt(mod, fqn):
        return isinstance(mod, torch.nn.Linear) and "lm_head" not in fqn
    if scheme == "int8":
        act = IntxFakeQuantizeConfig(torch.int8, "per_token", is_symmetric=False)
        w = IntxFakeQuantizeConfig(torch.int8, group_size=group_size)
        quantize_(m, QATConfig(activation_config=act, weight_config=w, step="prepare"), filter_fn=filt)
    else:
        # Must mirror train_qat.py: asymmetric int4 fake-quant, matching the
        # tinygemm v1 deployment codec.
        w = IntxFakeQuantizeConfig(torch.int4, group_size=group_size, is_symmetric=False)
        quantize_(m, QATConfig(weight_config=w, step="prepare"), filter_fn=filt)

    # 3. Load fine-tuned weights into the prepared model
    m.load_state_dict(qckpt["model_state"])

    # 4. Convert to real quantized layers
    if scheme == "int8":
        base = Int8DynamicActivationInt8WeightConfig()
    else:
        m.bfloat16()
        base = _int4_cfg(group_size)
    quantize_(m, QATConfig(base_config=base, step="convert"), filter_fn=filt)
    return m, cfg, scheme, group_size


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default=os.path.join(os.path.dirname(__file__), "runs"))
    ap.add_argument("--group_size", type=int, default=32)
    ap.add_argument("--gen_tokens", type=int, default=200)
    ap.add_argument("--prompt", type=str, default="\n")
    args = ap.parse_args()

    device = "cuda"
    vocab_size, stoi, itos = D.load_meta()
    val_data = D.load_split("val")
    train_data = D.load_split("train")
    splits = {"val": val_data, "train": train_data}

    fp_ckpt = os.path.join(args.out_dir, "ckpt_fp.pt")
    results = {}
    samples = {}
    weight_hists = {}
    batch_lat = {}

    prompt_ids = torch.tensor([[stoi[c] for c in args.prompt]], dtype=torch.long, device=device)

    # ----- FP -----
    print("=== FP ===")
    m_fp, cfg = build_fp_model(fp_ckpt, device)
    name, w_fp = first_linear_weight(m_fp)
    weight_hists["fp"] = (name, w_fp.tolist())
    ev = estimate_loss(m_fp, splits, cfg.block_size, 64, device)
    tps, _ = measure_tokens_per_sec(m_fp, prompt_ids, args.gen_tokens, device)
    samples["fp"] = generate_sample(m_fp, stoi, itos, args.prompt, args.gen_tokens, device)
    batch_lat["fp"] = measure_batch_latency(m_fp, cfg.block_size, [1, 8, 32], device)
    # Save fp-only state for size accounting (weights only, no optimizer)
    fp_only_path = os.path.join(args.out_dir, "weights_fp.pt")
    torch.save(m_fp.state_dict(), fp_only_path)
    results["fp"] = {
        "val_loss": ev["val"], "train_loss": ev["train"],
        "size_mb": file_size_mb(fp_only_path),
        "tokens_per_sec": tps,
    }
    del m_fp; torch.cuda.empty_cache()

    # ----- PTQ int8 -----
    print("=== PTQ int8 ===")
    m, _ = build_fp_model(fp_ckpt, device)
    apply_ptq(m, "int8", args.group_size)
    ev = estimate_loss(m, splits, cfg.block_size, 64, device)
    tps, _ = measure_tokens_per_sec(m, prompt_ids, args.gen_tokens, device)
    samples["ptq_int8"] = generate_sample(m, stoi, itos, args.prompt, args.gen_tokens, device)
    p = os.path.join(args.out_dir, "weights_ptq_int8.pt")
    torch.save(m.state_dict(), p)
    results["ptq_int8"] = {"val_loss": ev["val"], "train_loss": ev["train"],
                            "size_mb": file_size_mb(p), "tokens_per_sec": tps}
    del m; torch.cuda.empty_cache()

    # ----- QAT int8 -----
    print("=== QAT int8 (convert) ===")
    m, _, _, _ = load_qat_and_convert(
        os.path.join(args.out_dir, "ckpt_qat_int8.pt"), fp_ckpt, device
    )
    name, w_qat8 = first_linear_weight(m)
    if w_qat8 is not None:
        weight_hists["qat_int8"] = (name, w_qat8.tolist())
    ev = estimate_loss(m, splits, cfg.block_size, 64, device)
    tps, _ = measure_tokens_per_sec(m, prompt_ids, args.gen_tokens, device)
    samples["qat_int8"] = generate_sample(m, stoi, itos, args.prompt, args.gen_tokens, device)
    batch_lat["qat_int8"] = measure_batch_latency(m, cfg.block_size, [1, 8, 32], device)
    p = os.path.join(args.out_dir, "weights_qat_int8.pt")
    torch.save(m.state_dict(), p)
    results["qat_int8"] = {"val_loss": ev["val"], "train_loss": ev["train"],
                            "size_mb": file_size_mb(p), "tokens_per_sec": tps}
    del m; torch.cuda.empty_cache()

    # ----- PTQ int4 -----
    print("=== PTQ int4 ===")
    m, _ = build_fp_model(fp_ckpt, device)
    apply_ptq(m, "int4", args.group_size)
    ev = estimate_loss(m, splits, cfg.block_size, 64, device)
    tps, _ = measure_tokens_per_sec(m, prompt_ids, args.gen_tokens, device)
    samples["ptq_int4"] = generate_sample(m, stoi, itos, args.prompt, args.gen_tokens, device)
    p = os.path.join(args.out_dir, "weights_ptq_int4.pt")
    torch.save(m.state_dict(), p)
    results["ptq_int4"] = {"val_loss": ev["val"], "train_loss": ev["train"],
                            "size_mb": file_size_mb(p), "tokens_per_sec": tps}
    del m; torch.cuda.empty_cache()

    # ----- QAT int4 -----
    print("=== QAT int4 (convert) ===")
    m, _, _, _ = load_qat_and_convert(
        os.path.join(args.out_dir, "ckpt_qat_int4.pt"), fp_ckpt, device
    )
    name, w_qat4 = first_linear_weight(m)
    if w_qat4 is not None:
        weight_hists["qat_int4"] = (name, w_qat4.tolist())
    ev = estimate_loss(m, splits, cfg.block_size, 64, device)
    tps, _ = measure_tokens_per_sec(m, prompt_ids, args.gen_tokens, device)
    samples["qat_int4"] = generate_sample(m, stoi, itos, args.prompt, args.gen_tokens, device)
    batch_lat["qat_int4"] = measure_batch_latency(m, cfg.block_size, [1, 8, 32], device)
    p = os.path.join(args.out_dir, "weights_qat_int4.pt")
    torch.save(m.state_dict(), p)
    results["qat_int4"] = {"val_loss": ev["val"], "train_loss": ev["train"],
                            "size_mb": file_size_mb(p), "tokens_per_sec": tps}
    del m; torch.cuda.empty_cache()

    # ----- Derived insights -----
    fp_loss = results["fp"]["val_loss"]
    insights = {
        "ptq_vs_qat_int8_delta": results["ptq_int8"]["val_loss"] - results["qat_int8"]["val_loss"],
        "ptq_vs_qat_int4_delta": results["ptq_int4"]["val_loss"] - results["qat_int4"]["val_loss"],
        "qat_int8_gap_vs_fp": results["qat_int8"]["val_loss"] - fp_loss,
        "qat_int4_gap_vs_fp": results["qat_int4"]["val_loss"] - fp_loss,
        "compression_int8": results["fp"]["size_mb"] / results["qat_int8"]["size_mb"],
        "compression_int4": results["fp"]["size_mb"] / results["qat_int4"]["size_mb"],
        "speedup_int8": results["qat_int8"]["tokens_per_sec"] / results["fp"]["tokens_per_sec"],
        "speedup_int4": results["qat_int4"]["tokens_per_sec"] / results["fp"]["tokens_per_sec"],
    }

    metrics = {"results": results, "insights": insights, "batch_latency": batch_lat}
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(args.out_dir, "weight_hists.json"), "w") as f:
        json.dump(weight_hists, f)
    with open(os.path.join(args.out_dir, "samples.txt"), "w") as f:
        for k, v in samples.items():
            f.write(f"\n=========== {k} ===========\n{v}\n")

    print("\n--- summary ---")
    for k, v in results.items():
        print(f"{k:12s}  val={v['val_loss']:.4f}  size={v['size_mb']:.2f}MB  tok/s={v['tokens_per_sec']:.1f}")
    print("\n--- insights ---")
    for k, v in insights.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
