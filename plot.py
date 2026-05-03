import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default=os.path.join(os.path.dirname(__file__), "runs"))
    args = ap.parse_args()
    plot_dir = os.path.join(args.out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    fp = load_jsonl(os.path.join(args.out_dir, "log_fp.jsonl"))
    q8 = load_jsonl(os.path.join(args.out_dir, "log_qat_int8.jsonl"))
    q4 = load_jsonl(os.path.join(args.out_dir, "log_qat_int4.jsonl"))

    fp_steps = np.array([r["step"] for r in fp])
    fp_train = np.array([r["train_loss"] for r in fp])
    fp_lr = np.array([r["lr"] for r in fp])
    fp_gn = np.array([r["grad_norm"] for r in fp])
    fp_st = np.array([r["step_time"] for r in fp])
    fp_val_steps = np.array([r["step"] for r in fp if "val_loss" in r])
    fp_val = np.array([r["val_loss"] for r in fp if "val_loss" in r])

    fp_end = int(fp_steps.max()) if len(fp_steps) else 0

    def split_qat(log):
        train = [(r["step"], r["train_loss"]) for r in log if "train_loss" in r and r.get("step", 0) > 0]
        val = [(r["step"], r["val_loss"]) for r in log if "val_loss" in r]
        markers = {r.get("marker"): r["val_loss"] for r in log if "marker" in r}
        return np.array(train), np.array(val), markers

    q8_train, q8_val, q8_mark = split_qat(q8)
    q4_train, q4_val, q4_mark = split_qat(q4)

    # offset QAT steps so they begin where FP ended
    def shift(arr):
        if len(arr) == 0:
            return arr
        a = arr.copy().astype(float)
        a[:, 0] = a[:, 0] + fp_end
        return a

    q8_train_s = shift(q8_train)
    q8_val_s = shift(q8_val)
    q4_train_s = shift(q4_train)
    q4_val_s = shift(q4_val)

    # ---- 1. train loss overlay ----
    plt.figure(figsize=(9, 5))
    plt.plot(fp_steps, fp_train, color="tab:blue", alpha=0.4, lw=0.7, label="FP train")
    if len(q8_train_s):
        plt.plot(q8_train_s[:, 0], q8_train_s[:, 1], color="tab:orange", alpha=0.6, lw=0.7, label="QAT-int8 train")
    if len(q4_train_s):
        plt.plot(q4_train_s[:, 0], q4_train_s[:, 1], color="tab:red", alpha=0.6, lw=0.7, label="QAT-int4 train")
    plt.axvline(fp_end, color="gray", ls="--", lw=0.8, label="QAT insertion")
    plt.xlabel("step"); plt.ylabel("train loss"); plt.legend(); plt.title("Training loss")
    plt.tight_layout(); plt.savefig(f"{plot_dir}/loss_train.png", dpi=120); plt.close()

    # ---- 2. val loss overlay ----
    plt.figure(figsize=(9, 5))
    if len(fp_val_steps):
        plt.plot(fp_val_steps, fp_val, "o-", color="tab:blue", label="FP val")
    if len(q8_val_s):
        plt.plot(q8_val_s[:, 0], q8_val_s[:, 1], "o-", color="tab:orange", label="QAT-int8 val")
    if len(q4_val_s):
        plt.plot(q4_val_s[:, 0], q4_val_s[:, 1], "o-", color="tab:red", label="QAT-int4 val")
    # mark insertion shock points (step=0 in the original QAT log → fp_end after shift)
    if "post_insertion" in q8_mark:
        plt.scatter([fp_end], [q8_mark["post_insertion"]], marker="x", color="tab:orange", s=80, zorder=5, label="int8 post-insert")
    if "post_insertion" in q4_mark:
        plt.scatter([fp_end], [q4_mark["post_insertion"]], marker="x", color="tab:red", s=80, zorder=5, label="int4 post-insert")
    plt.axvline(fp_end, color="gray", ls="--", lw=0.8)
    plt.xlabel("step"); plt.ylabel("val loss"); plt.legend(); plt.title("Validation loss")
    plt.tight_layout(); plt.savefig(f"{plot_dir}/loss_val.png", dpi=120); plt.close()

    # ---- 3. QAT recovery zoom ----
    plt.figure(figsize=(9, 5))
    fp_final = float(fp_val[-1]) if len(fp_val) else None
    if fp_final is not None:
        plt.axhline(fp_final, color="tab:blue", ls="--", lw=1, label=f"FP final val={fp_final:.3f}")
    if "post_insertion" in q8_mark:
        plt.scatter([0], [q8_mark["post_insertion"]], marker="x", color="tab:orange", s=80, label="int8 post-insert")
    if len(q8_val):
        plt.plot(q8_val[:, 0], q8_val[:, 1], "o-", color="tab:orange", label="QAT-int8 recovery")
    if "post_insertion" in q4_mark:
        plt.scatter([0], [q4_mark["post_insertion"]], marker="x", color="tab:red", s=80, label="int4 post-insert")
    if len(q4_val):
        plt.plot(q4_val[:, 0], q4_val[:, 1], "o-", color="tab:red", label="QAT-int4 recovery")
    plt.xlabel("QAT fine-tune step"); plt.ylabel("val loss")
    plt.title("QAT insertion shock & recovery"); plt.legend()
    plt.tight_layout(); plt.savefig(f"{plot_dir}/qat_recovery.png", dpi=120); plt.close()

    # ---- 4. LR schedule ----
    plt.figure(figsize=(9, 4))
    plt.plot(fp_steps, fp_lr, color="tab:blue", label="FP")
    if q8:
        q8_lr = [(r["step"]+fp_end, r["lr"]) for r in q8 if "lr" in r]
        if q8_lr:
            a = np.array(q8_lr); plt.plot(a[:,0], a[:,1], color="tab:orange", label="QAT-int8")
    if q4:
        q4_lr = [(r["step"]+fp_end, r["lr"]) for r in q4 if "lr" in r]
        if q4_lr:
            a = np.array(q4_lr); plt.plot(a[:,0], a[:,1], color="tab:red", label="QAT-int4")
    plt.xlabel("step"); plt.ylabel("lr"); plt.yscale("log"); plt.legend(); plt.title("LR schedule")
    plt.tight_layout(); plt.savefig(f"{plot_dir}/lr_schedule.png", dpi=120); plt.close()

    # ---- 5. grad norm ----
    plt.figure(figsize=(9, 4))
    plt.plot(fp_steps, fp_gn, alpha=0.5, color="tab:blue", label="FP", lw=0.6)
    if q8:
        a = np.array([(r["step"]+fp_end, r["grad_norm"]) for r in q8 if "grad_norm" in r])
        if len(a): plt.plot(a[:,0], a[:,1], alpha=0.5, color="tab:orange", label="QAT-int8", lw=0.6)
    if q4:
        a = np.array([(r["step"]+fp_end, r["grad_norm"]) for r in q4 if "grad_norm" in r])
        if len(a): plt.plot(a[:,0], a[:,1], alpha=0.5, color="tab:red", label="QAT-int4", lw=0.6)
    plt.axvline(fp_end, color="gray", ls="--", lw=0.8)
    plt.xlabel("step"); plt.ylabel("grad norm"); plt.legend(); plt.title("Gradient norm")
    plt.tight_layout(); plt.savefig(f"{plot_dir}/grad_norm.png", dpi=120); plt.close()

    # ---- 6. step time ----
    plt.figure(figsize=(9, 4))
    plt.plot(fp_steps, fp_st * 1000, alpha=0.5, color="tab:blue", label="FP", lw=0.6)
    if q8:
        a = np.array([(r["step"]+fp_end, r["step_time"]) for r in q8 if "step_time" in r])
        if len(a): plt.plot(a[:,0], a[:,1]*1000, alpha=0.5, color="tab:orange", label="QAT-int8", lw=0.6)
    if q4:
        a = np.array([(r["step"]+fp_end, r["step_time"]) for r in q4 if "step_time" in r])
        if len(a): plt.plot(a[:,0], a[:,1]*1000, alpha=0.5, color="tab:red", label="QAT-int4", lw=0.6)
    plt.axvline(fp_end, color="gray", ls="--", lw=0.8)
    plt.xlabel("step"); plt.ylabel("step time (ms)"); plt.legend()
    plt.title("Wall-clock per training step (QAT step is slower due to fake-quant)")
    plt.tight_layout(); plt.savefig(f"{plot_dir}/step_time.png", dpi=120); plt.close()

    # ---- metrics-driven plots ----
    metrics_path = os.path.join(args.out_dir, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)
        results = metrics["results"]
        order = ["fp", "ptq_int8", "qat_int8", "ptq_int4", "qat_int4"]
        colors = ["tab:blue", "tab:olive", "tab:orange", "tab:brown", "tab:red"]
        labels = order

        def bar(values, ylabel, fname, title):
            plt.figure(figsize=(7, 4))
            plt.bar(labels, values, color=colors)
            plt.ylabel(ylabel); plt.title(title)
            for i, v in enumerate(values):
                plt.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
            plt.tight_layout(); plt.savefig(f"{plot_dir}/{fname}", dpi=120); plt.close()

        bar([results[k]["val_loss"] for k in order], "val loss", "bar_val_loss.png", "Validation loss")
        bar([results[k]["size_mb"] for k in order], "size (MB)", "bar_size_mb.png", "Checkpoint size on disk")
        bar([results[k]["tokens_per_sec"] for k in order], "tokens/sec",
            "bar_tokens_per_sec.png", "Inference tokens/sec (batch=1)")

        # ---- 10. tradeoff scatter ----
        plt.figure(figsize=(7, 5))
        for k, c in zip(order, colors):
            plt.scatter(results[k]["size_mb"], results[k]["val_loss"], color=c, s=120, label=k)
            plt.annotate(k, (results[k]["size_mb"], results[k]["val_loss"]),
                         textcoords="offset points", xytext=(6, 6))
        plt.xscale("log"); plt.xlabel("size MB (log)"); plt.ylabel("val loss")
        plt.title("Quality vs size — Pareto view"); plt.legend()
        plt.tight_layout(); plt.savefig(f"{plot_dir}/tradeoff_scatter.png", dpi=120); plt.close()

        # ---- 11. latency vs batch ----
        bl = metrics.get("batch_latency", {})
        if bl:
            plt.figure(figsize=(7, 4))
            for k in ["fp", "qat_int8", "qat_int4"]:
                if k in bl:
                    bs = sorted(int(b) for b in bl[k].keys())
                    tps = [bl[k][str(b) if isinstance(list(bl[k].keys())[0], str) else b] for b in bs]
                    plt.plot(bs, tps, "o-", label=k)
            plt.xlabel("batch size"); plt.ylabel("tokens/sec (forward)")
            plt.title("Forward-pass throughput vs batch size"); plt.legend()
            plt.xscale("log", base=2)
            plt.tight_layout(); plt.savefig(f"{plot_dir}/latency_vs_batch.png", dpi=120); plt.close()

    # ---- weight histograms ----
    wh_path = os.path.join(args.out_dir, "weight_hists.json")
    if os.path.exists(wh_path):
        with open(wh_path) as f:
            wh = json.load(f)
        if wh:
            plt.figure(figsize=(9, 5))
            for k, c in zip(["fp", "qat_int8", "qat_int4"], ["tab:blue", "tab:orange", "tab:red"]):
                if k in wh:
                    name, arr = wh[k]
                    plt.hist(arr, bins=120, alpha=0.5, label=f"{k} ({name})", color=c, density=True)
            plt.xlabel("weight value"); plt.ylabel("density")
            plt.title("Weight distribution: FP vs QAT-prepared (clustering near quant grid)")
            plt.legend(); plt.tight_layout()
            plt.savefig(f"{plot_dir}/weight_hist.png", dpi=120); plt.close()

    print(f"Plots written to {plot_dir}")


if __name__ == "__main__":
    main()
