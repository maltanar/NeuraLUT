#  This file is part of NeuraLUT / ConvLUT reproduction.
#  Licensed under the Apache License 2.0.

import os
import json
import time
import random
from argparse import ArgumentParser
from functools import reduce

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from neuralut.convlut_models import CONVLUT_CONFIGS, ConvLUTModel
from neuralut.convlut_datasets import (
    get_cifar10_datasets,
    get_kws_datasets,
    get_vww_datasets,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model: ConvLUTModel, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for data, target in loader:
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        logits = model(data)
        preds = logits.argmax(dim=-1)
        correct += preds.eq(target).sum().item()
        total += target.size(0)
    return 100.0 * float(correct) / max(1, total)


def build_optimizer(model: ConvLUTModel, lr: float, weight_decay: float) -> optim.Optimizer:
    decay_exclusions = ["bn", "bias", "learned_value"]
    decay_params = []
    no_decay_params = []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(exc in pname for exc in decay_exclusions):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.999),
    )


def main() -> None:
    parser = ArgumentParser(description="ConvLUT (arXiv:2611.11507) Iterative Pruning QAT Trainer")
    parser.add_argument("--arch", type=str, required=True, choices=list(CONVLUT_CONFIGS.keys()))
    parser.add_argument("--data-dir", type=str, required=True, help="Root directory for dataset storage")
    parser.add_argument("--output-dir", type=str, required=True, help="Directory for checkpoints and logs")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--finetune-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--wd", type=float, default=1e-5, help="PolyLUT exponential regularizer scale")
    parser.add_argument("--wd1", type=float, default=0.03, help="PolyLUT exponential regularizer exponent factor")
    parser.add_argument("--width-n", type=int, default=16, help="Hidden width of NeuraLUT MLP surrogate")
    parser.add_argument("--tau", type=float, default=10.0, help="GroupSum temperature scaling")
    parser.add_argument("--warmup-epochs", type=int, default=20, help="Initial unpruned warmup epochs")
    parser.add_argument("--num-stages", type=int, default=15, help="Number of iterative pruning stages T")
    parser.add_argument("--early-epochs", type=int, default=40, help="Retraining epochs for first 5 prune stages")
    parser.add_argument("--mid-epochs", type=int, default=10, help="Retraining epochs for middle prune stages")
    parser.add_argument("--late-epochs", type=int, default=20, help="Retraining epochs for final 5 prune stages")
    parser.add_argument("--finetune-epochs", type=int, default=200, help="Final unregularized fine-tune epochs")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint in output-dir if present")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== ConvLUT Training: {args.arch} on {device} ===")
    print(f"Args: {json.dumps(vars(args), indent=2)}")

    cfg = CONVLUT_CONFIGS[args.arch]
    dataset_name = cfg["dataset"]
    if dataset_name == "cifar10":
        ds_dict = get_cifar10_datasets(args.data_dir, seed=args.seed)
    elif dataset_name == "kws":
        ds_dict = get_kws_datasets(args.data_dir, seed=args.seed)
    elif dataset_name == "vww":
        ds_dict = get_vww_datasets(args.data_dir, seed=args.seed)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    train_loader = DataLoader(
        ds_dict["train"],
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = DataLoader(
        ds_dict["valid"],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        ds_dict["test"],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    print(
        f"Dataset '{dataset_name}' loaded: train={len(ds_dict['train'])}, "
        f"valid={len(ds_dict['valid'])}, test={len(ds_dict['test'])}"
    )

    model = ConvLUTModel(args.arch, width_n=args.width_n, tau=args.tau).to(device)
    print(f"Model {args.arch} initialized | Theoretical 6-LUTs: {model.theoretical_6lut_count():,d}")

    class_weights = ds_dict.get("class_weights")
    if class_weights is not None:
        class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    schedule = model.build_pruning_schedule(
        num_stages=args.num_stages,
        early_epochs=args.early_epochs,
        mid_epochs=args.mid_epochs,
        late_epochs=args.late_epochs,
    )

    # Build phase list: [("warmup", initial_fanins, warmup_epochs), ("stage_0", ...), ..., ("finetune", final_fanins, finetune_epochs)]
    phases = []
    if args.warmup_epochs > 0:
        init_fanins = [layer.get_max_fanin() for layer in model.neq_layers]
        phases.append(("warmup", init_fanins, args.warmup_epochs, True, args.lr))
    for s_idx, (s_fanins, s_epochs) in enumerate(schedule):
        if s_epochs > 0:
            phases.append((f"prune_stage_{s_idx+1}", s_fanins, s_epochs, True, args.lr))
    final_fanins = [layer.fan_in for layer in model.neq_layers]
    if args.finetune_epochs > 0:
        phases.append(("finetune", final_fanins, args.finetune_epochs, False, args.finetune_lr))

    ckpt_latest_path = os.path.join(args.output_dir, "checkpoint_latest.pt")
    ckpt_best_path = os.path.join(args.output_dir, "checkpoint_best.pt")
    metrics_jsonl = os.path.join(args.output_dir, "metrics.jsonl")

    start_phase_idx = 0
    start_epoch_in_phase = 0
    global_epoch = 0
    best_val_acc = 0.0
    best_test_acc = 0.0

    if args.resume and os.path.exists(ckpt_latest_path):
        ckpt = torch.load(ckpt_latest_path, map_location=device)
        model.load_state_dict(ckpt["model_dict"])
        start_phase_idx = ckpt["phase_idx"]
        start_epoch_in_phase = ckpt["epoch_in_phase"] + 1
        global_epoch = ckpt["global_epoch"] + 1
        best_val_acc = ckpt.get("best_val_acc", 0.0)
        best_test_acc = ckpt.get("best_test_acc", 0.0)
        print(f"Resumed from {ckpt_latest_path} at phase {start_phase_idx}, epoch {start_epoch_in_phase}, global_epoch {global_epoch}")

    for p_idx in range(start_phase_idx, len(phases)):
        phase_name, target_fanins, num_epochs, use_reg, phase_lr = phases[p_idx]
        if p_idx > start_phase_idx or start_epoch_in_phase == 0:
            if phase_name != "warmup":
                model.apply_pruning_stage(target_fanins)
            start_epoch_in_phase = 0

        print(
            f"\n--- Phase [{p_idx+1}/{len(phases)}] {phase_name} | "
            f"epochs={num_epochs} | reg={use_reg} | lr={phase_lr} | fan_ins={target_fanins} ---"
        )

        optimizer = build_optimizer(model, lr=phase_lr, weight_decay=args.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, num_epochs * len(train_loader)), eta_min=phase_lr * 0.02)

        # Fast-forward scheduler if resuming mid-phase
        if start_epoch_in_phase > 0:
            for _ in range(start_epoch_in_phase * len(train_loader)):
                scheduler.step()

        for ep in range(start_epoch_in_phase, num_epochs):
            t0 = time.time()
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for data, target in train_loader:
                data = data.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)

                logits = model(data)
                ce_loss = criterion(logits, target)
                if use_reg and args.wd > 0:
                    reg_loss = model.poly_regularizer(args.wd, args.wd1)
                    loss = ce_loss + reg_loss
                else:
                    loss = ce_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                scheduler.step()

                running_loss += ce_loss.item() * target.size(0)
                preds = logits.detach().argmax(dim=-1)
                correct += preds.eq(target).sum().item()
                total += target.size(0)

            train_loss = running_loss / max(1, total)
            train_acc = 100.0 * float(correct) / max(1, total)
            val_acc = evaluate(model, val_loader, device)
            # Evaluate test set on final stage / finetune or every 5 epochs
            if phase_name == "finetune" or (ep == num_epochs - 1) or (global_epoch % 5 == 0):
                test_acc = evaluate(model, test_loader, device)
            else:
                test_acc = -1.0

            dt = time.time() - t0
            is_final_fanin = all(f == layer.fan_in for f, layer in zip(target_fanins, model.neq_layers))
            if is_final_fanin and val_acc > best_val_acc:
                best_val_acc = val_acc
                if test_acc < 0:
                    test_acc = evaluate(model, test_loader, device)
                best_test_acc = test_acc
                torch.save(
                    {
                        "arch": args.arch,
                        "model_dict": model.state_dict(),
                        "val_acc": val_acc,
                        "test_acc": test_acc,
                        "global_epoch": global_epoch,
                        "phase_name": phase_name,
                    },
                    ckpt_best_path,
                )

            torch.save(
                {
                    "arch": args.arch,
                    "model_dict": model.state_dict(),
                    "phase_idx": p_idx,
                    "epoch_in_phase": ep,
                    "global_epoch": global_epoch,
                    "best_val_acc": best_val_acc,
                    "best_test_acc": best_test_acc,
                },
                ckpt_latest_path,
            )

            record = {
                "global_epoch": global_epoch,
                "phase": phase_name,
                "epoch_in_phase": ep,
                "fan_ins": target_fanins,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 2),
                "val_acc": round(val_acc, 2),
                "test_acc": round(test_acc, 2) if test_acc >= 0 else None,
                "best_val_acc": round(best_val_acc, 2),
                "best_test_acc": round(best_test_acc, 2),
                "time_s": round(dt, 1),
            }
            with open(metrics_jsonl, "a") as f:
                f.write(json.dumps(record) + "\n")

            test_str = f"{test_acc:.2f}%" if test_acc >= 0 else "N/A"
            print(
                f"[Epoch {global_epoch:04d} | {phase_name} {ep+1}/{num_epochs}] "
                f"Loss: {train_loss:.4f} | Train: {train_acc:.2f}% | Val: {val_acc:.2f}% | "
                f"Test: {test_str} | Best Test (at F*): {best_test_acc:.2f}% ({dt:.1f}s)"
            )
            global_epoch += 1

    # Final L-LUT truth-table conversion and verification on best checkpoint
    print("\n=== Verifying L-LUT Truth-Table Conversion on Best Checkpoint ===")
    if os.path.exists(ckpt_best_path):
        best_ckpt = torch.load(ckpt_best_path, map_location=device)
        model.load_state_dict(best_ckpt["model_dict"])
    model.eval()
    neq_test_acc = evaluate(model, test_loader, device)
    model.generate_truth_tables(verbose=True)
    model.lut_inference()
    lut_test_acc = evaluate(model, test_loader, device)
    print(f"Final Verification [{args.arch}]: NEQ Test Acc = {neq_test_acc:.2f}% | L-LUT Test Acc = {lut_test_acc:.2f}%")

    summary = {
        "arch": args.arch,
        "best_val_acc": best_val_acc,
        "neq_test_acc": neq_test_acc,
        "lut_test_acc": lut_test_acc,
        "theoretical_6luts": model.theoretical_6lut_count(),
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
