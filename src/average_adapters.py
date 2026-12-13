"""Average LoRA adapters of the same shape into one adapter of the same rank and parameter count.

Adapters trained from different seeds start from different random A matrices, so averaging A and B
separately is meaningless. This averages each module's weight change B @ A (the scaling is identical
across the inputs) and re-factors it with a truncated SVD at the original rank.
"""
import argparse
import json
import shutil
from pathlib import Path


def main():
    import torch
    from safetensors.torch import load_file, save_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("adapters", type=Path, nargs="+")
    parser.add_argument("--weights", type=float, nargs="+", help="Mixing weights (default: equal)")
    args = parser.parse_args()
    weights = args.weights or [1.0] * len(args.adapters)
    if len(weights) != len(args.adapters):
        parser.error("one weight per adapter")
    weights = [w / sum(weights) for w in weights]
    configs = [json.loads((a / "adapter_config.json").read_text()) for a in args.adapters]
    shape_keys = ("r", "lora_alpha", "rank_pattern", "alpha_pattern", "use_rslora", "use_dora")
    if any({k: c[k] for k in shape_keys} != {k: configs[0][k] for k in shape_keys} or
           set(c["target_modules"]) != set(configs[0]["target_modules"]) for c in configs):
        raise SystemExit("adapters differ in shape")
    tensors = [load_file(a / "adapter_model.safetensors") for a in args.adapters]
    merged, report = {}, {}
    for key_a in sorted(k for k in tensors[0] if ".lora_A." in k):
        key_b = key_a.replace(".lora_A.", ".lora_B.")
        rank = tensors[0][key_a].shape[0]
        delta = sum(w * (t[key_b].double() @ t[key_a].double()) for w, t in zip(weights, tensors))
        u, s, vh = torch.linalg.svd(delta, full_matrices=False)
        root = s[:rank].sqrt()
        merged[key_b] = (u[:, :rank] * root).to(tensors[0][key_b].dtype).contiguous()
        merged[key_a] = (root[:, None] * vh[:rank]).to(tensors[0][key_a].dtype).contiguous()
        report[key_a.replace(".lora_A.weight", "")] = float((s[:rank] ** 2).sum() / (s ** 2).sum())
    if set(merged) != set(tensors[0]):
        raise SystemExit("unexpected tensors in adapter")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in (args.adapters[0]).iterdir():
        if name.name != "adapter_model.safetensors" and name.is_file():
            shutil.copy2(name, args.output / name.name)
    save_file(merged, str(args.output / "adapter_model.safetensors"), metadata={"format": "pt"})
    kept = sorted(report.values())
    summary = dict(adapters=[str(a) for a in args.adapters], weights=weights,
                   parameters=sum(t.numel() for t in merged.values()),
                   energy_kept_min=kept[0], energy_kept_median=kept[len(kept) // 2])
    (args.output / "average.json").write_text(json.dumps(dict(summary, per_module=report), indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
