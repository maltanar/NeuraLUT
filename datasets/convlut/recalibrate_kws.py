#  This file is part of NeuraLUT / ConvLUT reproduction.
#  Licensed under the Apache License 2.0.

import json
import os
import time
from argparse import ArgumentParser

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from neuralut.convlut_datasets import get_kws_datasets
from neuralut.convlut_models import CONVLUT_CONFIGS, ConvLUTModel


@torch.no_grad()
def evaluate(model: ConvLUTModel, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for data, target in loader:
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        preds = model(data).argmax(dim=-1)
        correct += preds.eq(target).sum().item()
        total += target.size(0)
    return 100.0 * float(correct) / max(1, total)


def build_optimizer(model: ConvLUTModel, lr: float, weight_decay: float) -> optim.Optimizer:
    decay_exclusions = ["bn", "bias", "learned_value"]
    decay_params, no_decay_params = [], []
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
    parser = ArgumentParser(description="KWS damped-weight (w^0.25) recalibration fine-tune at F*")
    parser.add_argument("--arch", type=str, required=True, choices=["DS-CNN-A", "DS-CNN-B"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--width-n", type=int, default=16)
    parser.add_argument("--tau", type=float, default=10.0)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_dict = get_kws_datasets(args.data_dir, seed=42)
    train_ds, val_ds, test_ds = ds_dict["train"], ds_dict["valid"], ds_dict["test"]
    class_weights = ds_dict.get("class_weights")
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=False
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = ConvLUTModel(args.arch, width_n=args.width_n, tau=args.tau).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_dict"])

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_val_acc = 0.0
    best_test_acc = 0.0
    ckpt_best_path = os.path.join(args.output_dir, "checkpoint_best.pt")

    for ep in range(args.epochs):
        t0 = time.time()
        model.train()
        for data, target in train_loader:
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(data), target)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_acc = evaluate(model, val_loader, device)
        test_acc = evaluate(model, test_loader, device)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_test_acc = test_acc
            torch.save(
                {
                    "arch": args.arch,
                    "model_dict": model.state_dict(),
                    "val_acc": val_acc,
                    "test_acc": test_acc,
                },
                ckpt_best_path,
            )
        print(f"[Recal Ep {ep+1:02d}/{args.epochs}] Val: {val_acc:.2f}% | Test: {test_acc:.2f}% | Best Test: {best_test_acc:.2f}% ({time.time()-t0:.1f}s)")

    best_ckpt = torch.load(ckpt_best_path, map_location=device)
    model.load_state_dict(best_ckpt["model_dict"])
    model.eval()
    neq_test_acc = evaluate(model, test_loader, device)
    model.generate_truth_tables(verbose=True)
    model.lut_inference()
    lut_test_acc = evaluate(model, test_loader, device)
    print(f"Final Recal Verification [{args.arch}]: NEQ Test Acc = {neq_test_acc:.2f}% | L-LUT Test Acc = {lut_test_acc:.2f}%")

    summary = {
        "arch": args.arch,
        "best_val_acc": round(best_val_acc, 2),
        "neq_test_acc": round(neq_test_acc, 2),
        "lut_test_acc": round(lut_test_acc, 2),
        "paper_target_acc": CONVLUT_CONFIGS[args.arch]["paper_acc"],
        "theoretical_6luts": model.theoretical_6lut_count(),
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
