import argparse
import csv
import json
import platform
import random
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from PIL import Image, __version__ as pillow_version
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from verify_an_e1_001 import CLASSES, OUT, ROOT, digest, verify


class Photos(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label, image_id, group = self.rows[index]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label, image_id, group


def divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def summary(rows):
    matrix = [[0] * len(CLASSES) for _ in CLASSES]
    for _, actual, predicted, _, _ in rows:
        matrix[actual][predicted] += 1
    by_class = {}
    for i, name in enumerate(CLASSES):
        tp = matrix[i][i]
        support = sum(matrix[i])
        fp = sum(row[i] for row in matrix) - tp
        fn = support - tp
        tn = len(rows) - tp - fp - fn
        by_class[name] = {
            "support": support, "precision": divide(tp, tp + fp),
            "recall": divide(tp, support), "f1": divide(2 * tp, 2 * tp + fp + fn),
            "specificity": divide(tn, tn + fp),
        }
    return {
        "accuracy": divide(sum(matrix[i][i] for i in range(len(CLASSES))), len(rows)),
        "macro_f1": sum(item["f1"] for item in by_class.values()) / len(CLASSES),
        "confusion_true_rows_predicted_columns": matrix, "by_class": by_class,
    }


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    rows = []
    loss = 0.0
    for images, labels, ids, groups in loader:
        logits = model(images.cuda(non_blocking=True))
        loss += F.cross_entropy(logits, labels.cuda(non_blocking=True), reduction="sum").item()
        confidence, predictions = logits.softmax(dim=1).max(dim=1)
        rows.extend(zip(ids.tolist(), labels.tolist(), predictions.tolist(),
                        confidence.tolist(), groups.tolist()))
    return {**summary(rows), "loss": loss / len(rows)}, rows


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if run.parent != OUT or run.exists():
        parser.error("use a new run directory directly under experiments/AN-E1-001")
    run.mkdir()
    seed, size, batch, epochs, workers = 42, 224, 64, 5, 4
    learning_rate, decay = 0.0003, 0.01
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("high")
    torch.ones(1, device="cuda").add_(1)
    torch.cuda.synchronize()
    rows, integrity = verify()
    dump(run / "verification.json", integrity)
    weights = OUT / "mobilenet_v3_small-047dcff4.pth"
    weight_hash = digest(weights.read_bytes())
    assert weight_hash.startswith("047dcff4")
    model = torchvision.models.mobilenet_v3_small(weights=None)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(CLASSES))
    model = model.to(device="cuda", memory_format=torch.channels_last)
    parameters = sum(p.numel() for p in model.parameters())
    config = {
        "architecture": "mobilenet_v3_small", "initialization": weights.name,
        "initialization_sha256": weight_hash, "dataset": "DATA-AN-004-G4",
        "classes": CLASSES, "input": [size, size], "resize": "bilinear direct",
        "normalization": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "train_augmentation": "horizontal flip p=0.5",
        "epochs": epochs, "batch": batch, "workers": workers, "seed": seed,
        "loss": "cross_entropy", "optimizer": "AdamW", "learning_rate": learning_rate,
        "weight_decay": decay, "parameter_count": parameters, "fine_tuning": "all layers",
        "selection": "max valid macro F1, first epoch on ties",
        "training_precision": "bfloat16 autocast with fp32 weights", "evaluation_precision": "fp32",
        "cudnn_deterministic": True, "cudnn_benchmark": False, "matmul_precision": "high",
        "gpu": torch.cuda.get_device_name(), "compute_capability": torch.cuda.get_device_capability(),
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "pillow": pillow_version, "python": platform.python_version(),
        "base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_sha256": {name: digest((ROOT / "exploration" / name).read_bytes())
                          for name in ("train_an_e1_001.py", "verify_an_e1_001.py")},
    }
    dump(run / "config.json", config)
    print(json.dumps(config), flush=True)
    normalize = transforms.Normalize(config["normalization"]["mean"], config["normalization"]["std"])
    resize = transforms.Resize((size, size))
    train_tf = transforms.Compose([resize, transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize])
    eval_tf = transforms.Compose([resize, transforms.ToTensor(), normalize])
    options = dict(batch_size=batch, num_workers=workers, pin_memory=True, persistent_workers=True)
    train_loader = DataLoader(Photos(rows["train"], train_tf), shuffle=True,
                              generator=torch.Generator().manual_seed(seed), **options)
    valid_loader = DataLoader(Photos(rows["valid"], eval_tf), **options)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=decay)
    history, best_value, best_epoch = [], -1.0, None
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    best = run / "best.pth"
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        loss_sum = 0.0
        for images, labels, _, _ in train_loader:
            images = images.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last)
            labels = labels.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
        valid, _ = evaluate(model, valid_loader)
        if valid["macro_f1"] > best_value:
            best_value, best_epoch = valid["macro_f1"], epoch
            temporary = best.with_suffix(".tmp")
            torch.save(model.state_dict(), temporary)
            temporary.replace(best)
        record = {"epoch": epoch, "train_optimization_loss": loss_sum / len(rows["train"]),
                  "valid": valid, "seconds": time.perf_counter() - epoch_start}
        history.append(record)
        dump(run / "history.json", history)
        print(json.dumps(record), flush=True)
    training_seconds = time.perf_counter() - started
    train_allocated = torch.cuda.max_memory_allocated()
    train_reserved = torch.cuda.max_memory_reserved()
    model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True))
    train_eval_loader = DataLoader(Photos(rows["train"], eval_tf), **options)
    train, train_rows = evaluate(model, train_eval_loader)
    valid, valid_rows = evaluate(model, valid_loader)
    for split, predictions in (("train", train_rows), ("valid", valid_rows)):
        with (run / f"{split}_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["coco_image_id", "actual", "predicted", "max_softmax", "P-0004"])
            writer.writerows((i, CLASSES[a], CLASSES[p], c, g) for i, a, p, c, g in predictions)
    result = {
        "best_epoch": best_epoch, "training_seconds_with_epoch_validation": training_seconds,
        "training_peak_allocated_bytes": train_allocated, "training_peak_reserved_bytes": train_reserved,
        "run_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "run_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "weights_bytes": best.stat().st_size, "weights_sha256": digest(best.read_bytes()),
        "train": train, "valid": valid,
        "train_P-0004": summary([row for row in train_rows if row[-1]]),
        "train_outside_P-0004": summary([row for row in train_rows if not row[-1]]),
    }
    dump(run / "metrics.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

