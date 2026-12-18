import sys
import csv
import json
import math
import copy
import time
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import configs.cfgIMAGENET100 as cfg
from configs.cfgANY import DEVICE, TIME

from common.utils import Logger, set_seed, count_parameters
from common.layers.sakan import SaKANLayer
from common.layers.sakan_fast import SaKANFastConv2dLayer
from common.layers.kan import KALayer
from common.layers.kan_conv import KANConv2dLayer

from archs.residual import build_models

# ============================================================
# CONFIG
# ============================================================

DATA_ROOT = Path(cfg.DATA_ROOT)
CHECKPOINT_DIR = Path(cfg.CHECKPOINT_DIR)
RESULTS_FILE = Path(cfg.RESULTS_FILE)

MODEL = {
    "stem_channels": cfg.RESNET_STEM_CHANNELS,
    "stem_kernel_size": cfg.RESNET_KERNEL_SIZE,
    "stem_stride": cfg.RESNET_STEM_STRIDE,
    "stem_padding": cfg.RESNET_STEM_PADDING,
    "maxpool_kernel_size": cfg.RESNET_MAXPOOL_KERNEL_SIZE,
    "maxpool_stride": cfg.RESNET_MAXPOOL_STRIDE,
    "maxpool_padding": cfg.RESNET_MAXPOOL_PADDING,
    "blocks": cfg.RESNET_BLOCKS,
    "channels": cfg.RESNET_CHANNELS,
    "shortcut_kernel_size": cfg.RESNET_SHORTCUT_KERNEL_SIZE,
    "use_norm": cfg.RESNET_USE_NORM,
    "zero_init_residual": cfg.RESNET_ZERO_INIT_RESIDUAL,
    "num_classes": cfg.NUM_CLASSES,
}

# Independent architecture settings of KAN-ResNet (nothing is shared with MODEL).
KAN_MODEL = {
    "stem_channels": cfg.KAN_STEM_CHANNELS,
    "stem_kernel_size": cfg.KAN_KERNEL_SIZE,
    "stem_stride": cfg.KAN_STEM_STRIDE,
    "stem_padding": cfg.KAN_STEM_PADDING,
    "maxpool_kernel_size": cfg.KAN_MAXPOOL_KERNEL_SIZE,
    "maxpool_stride": cfg.KAN_MAXPOOL_STRIDE,
    "maxpool_padding": cfg.KAN_MAXPOOL_PADDING,
    "blocks": cfg.KAN_BLOCKS,
    "channels": cfg.KAN_CHANNELS,
    "shortcut_kernel_size": cfg.KAN_SHORTCUT_KERNEL_SIZE,
    "use_norm": cfg.KAN_USE_NORM,
    "spline_groups": cfg.SPLINE_GROUPS,
    "zero_init_residual": cfg.KAN_ZERO_INIT_RESIDUAL,
    "num_classes": cfg.NUM_CLASSES,
}

# ============================================================
# DATASET
# ============================================================

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RAM_CACHE_MAX_BYTES = cfg.RAM_CACHE_GB * 1024 ** 3
RAM_CACHE_USED = [0]  # one budget for ALL datasets (train + val share it)


class ImageNet100Dataset(Dataset):
    """ImageNet100 from class folders. Optionally caches resized images in RAM."""

    def __init__(self, directories, class_to_idx, transform, cache):
        self.transform = transform
        self.samples = []

        for directory in directories:
            for class_dir in sorted(directory.iterdir()):
                if not class_dir.is_dir() or class_dir.name not in class_to_idx:
                    continue

                for path in class_dir.rglob("*"):
                    if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                        self.samples.append((path, class_to_idx[class_dir.name]))

        if not self.samples:
            raise RuntimeError("No images found. Check DATA_ROOT, TRAIN_DIRS and VAL_DIR.")

        self.ram_images = [None] * len(self.samples) if cache else None

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        image = self.ram_images[index] if self.ram_images is not None else None

        if image is None:
            with Image.open(path) as file:
                image = transforms.functional.resize(file.convert("RGB"), cfg.RESIZE_SIZE)

            if self.ram_images is not None:
                size = image.width * image.height * 3

                if RAM_CACHE_USED[0] + size <= RAM_CACHE_MAX_BYTES:
                    self.ram_images[index] = image
                    RAM_CACHE_USED[0] += size

        return self.transform(image), label


class EvenSubset(Dataset):
    """`count` images evenly spread over the dataset (all classes)."""

    def __init__(self, dataset, count):
        step = max(len(dataset) // max(count, 1), 1)
        self.dataset = dataset
        self.indices = list(range(0, len(dataset), step))[:count]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]


def build_datasets():
    train_directories = [DATA_ROOT / name for name in cfg.TRAIN_DIRS]
    val_directories = [DATA_ROOT / cfg.VAL_DIR]

    classes = sorted({
        class_dir.name
        for directory in train_directories
        for class_dir in directory.iterdir()
        if class_dir.is_dir()
    })

    if len(classes) != cfg.NUM_CLASSES:
        raise RuntimeError(f"Expected {cfg.NUM_CLASSES} classes, found {len(classes)}")

    class_to_idx = {name: i for i, name in enumerate(classes)}

    # Both transforms return raw images in [0, 1]; normalization is done on the GPU (see preprocess).
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(cfg.IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor()
    ])

    val_transform = transforms.Compose([
        transforms.Resize(cfg.RESIZE_SIZE),
        transforms.CenterCrop(cfg.IMAGE_SIZE),
        transforms.ToTensor()
    ])

    cache = cfg.NUM_WORKERS == 0

    train_dataset = ImageNet100Dataset(train_directories, class_to_idx, train_transform, cache)
    val_dataset = ImageNet100Dataset(val_directories, class_to_idx, val_transform, cache)

    if cfg.TRAIN_IMAGES_LIMIT:
        train_dataset = EvenSubset(train_dataset, cfg.TRAIN_IMAGES_LIMIT)

    if cfg.VAL_IMAGES_LIMIT:
        val_dataset = EvenSubset(val_dataset, cfg.VAL_IMAGES_LIMIT)

    return train_dataset, val_dataset, class_to_idx

# ============================================================
# TRAIN / TEST
# ============================================================

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEVICE)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEVICE)


def preprocess(x):
    return (x - MEAN) / STD


def make_lr_function(total_steps, warmup_steps, max_lr):
    """Linear warmup, then cosine decay to max_lr * LR_FINAL_RATIO or a constant lr (cfg.LR_SCHEDULE); evaluated at every batch."""

    final_lr = max_lr * cfg.LR_FINAL_RATIO

    def lr_at(step):
        if step < warmup_steps:
            return max_lr * (step + 1) / warmup_steps

        if cfg.LR_SCHEDULE == "constant":
            return max_lr

        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return final_lr + 0.5 * (max_lr - final_lr) * (1.0 + math.cos(math.pi * progress))

    return lr_at


def build_optimizer(model, lr):
    """AdamW. No weight decay for BatchNorm, biases and spline coefficients `v`."""

    decay = []
    no_decay = []

    for name, parameter in model.named_parameters():
        if parameter.ndim < 2 or name.endswith(".v"):
            no_decay.append(parameter)
        else:
            decay.append(parameter)

    return torch.optim.AdamW([
        {"params": decay, "weight_decay": cfg.WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=lr)


def train_one_epoch(model, loader, optimizer, criterion, lr_at, epoch):
    model.train()

    epoch_start = time.time()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch, (xb, yb) in enumerate(loader):
        lr = lr_at((epoch - 1) * len(loader) + batch)

        for group in optimizer.param_groups:
            group["lr"] = lr

        xb = preprocess(xb.to(DEVICE, non_blocking=True))
        yb = yb.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(xb)
        loss = criterion(logits, yb)

        loss.backward()

        grad_norm = nn.utils.clip_grad_norm_(
            model.parameters(),
            cfg.GRAD_CLIP_NORM if cfg.GRAD_CLIP_NORM > 0 else float("inf")
        )

        optimizer.step()

        total_loss += loss.item() * len(xb)
        total_correct += (logits.argmax(dim=1) == yb).sum().item()
        total_samples += len(xb)

        if (batch + 1) % cfg.LOG_INTERVAL == 0 or batch + 1 == len(loader):
            print(
                f"  batch {batch + 1}/{len(loader)} "
                f"loss={total_loss / total_samples:.4f} "
                f"accuracy={100.0 * total_correct / total_samples:.2f}% "
                f"lr={lr:.6f} |grad|={float(grad_norm):.3f} "
                f"{(time.time() - epoch_start) / (batch + 1):.2f} s/batch",
                flush=True
            )

    return total_loss / total_samples, 100.0 * total_correct / total_samples


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for xb, yb in loader:
        xb = preprocess(xb.to(DEVICE, non_blocking=True))
        yb = yb.to(DEVICE, non_blocking=True)

        logits = model(xb)
        loss = criterion(logits, yb)

        total_loss += loss.item() * len(xb)
        total_correct += (logits.argmax(dim=1) == yb).sum().item()
        total_samples += len(xb)

    return total_loss / total_samples, 100.0 * total_correct / total_samples


# Trains the model for EPOCHS epochs.
# Returns the metrics of the last epoch, the best accuracy, elapsed time and the history.
def train_model(model, name, train_loader, val_loader, class_to_idx, lr):
    model = model.to(DEVICE)

    file_name = "".join(c if c.isalnum() else "_" for c in name)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.LABEL_SMOOTHING)
    optimizer = build_optimizer(model, lr)

    steps = len(train_loader)
    lr_at = make_lr_function(cfg.EPOCHS * steps, int(cfg.WARMUP_EPOCHS * steps), lr)

    best_accuracy = 0.0
    history = []
    start = time.time()

    for epoch in range(1, cfg.EPOCHS + 1):
        epoch_start = time.time()

        print(f"\n--- {name}: epoch {epoch}/{cfg.EPOCHS} ---", flush=True)

        train_loss, train_accuracy = train_one_epoch(
            model, train_loader, optimizer, criterion, lr_at, epoch
        )

        val_loss, val_accuracy = evaluate(model, val_loader, criterion)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "epoch_seconds": time.time() - epoch_start,
        })

        print(
            f"epoch={epoch:3d} "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.2f}% "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.2f}% "
            f"time={(time.time() - epoch_start) / 60:.2f} min",
            flush=True
        )

        checkpoint = {
            "model": model.state_dict(),
            "epoch": epoch,
            "best_accuracy": max(best_accuracy, val_accuracy),
            "class_to_idx": class_to_idx,
            "model_name": name,
            "history": history,
        }

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy

            if cfg.SAVE_BEST_CHECKPOINT:
                torch.save(checkpoint, CHECKPOINT_DIR / f"{file_name}_best.pth")

        if cfg.SAVE_LAST_CHECKPOINT:
            torch.save(checkpoint, CHECKPOINT_DIR / f"{file_name}_last.pth")

    return history[-1]["val_loss"], history[-1]["val_accuracy"], best_accuracy, time.time() - start, history

# ============================================================
# COMPLEXITY
# ============================================================

@torch.no_grad()
def estimate_operations(model):
    """
    GFLOPs as if the layers were ordinary convolutions / linear layers (multiply-adds x 2).
    The spline branch (B-spline basis evaluation) is NOT counted: it is not a matrix product.
    """

    counter = {"flops": 0}
    handles = []

    def conv_hook(module, inputs, output):
        batch, out_channels, height, width = output.shape

        if isinstance(module, nn.Conv2d):
            patch = module.in_channels * module.kernel_size[0] * module.kernel_size[1]
        else:
            patch = module.in_channels * module.kernel_size ** 2

        counter["flops"] += 2 * batch * height * width * out_channels * patch

    def kan_conv_hook(module, inputs, output):
        # every edge = silu + n_spline basis functions -> (n_spline + 1) times more multiply-adds than a conv
        batch, out_channels, height, width = output.shape
        patch = module.in_channels * (module.n_spline + 1) * module.kernel_size ** 2
        counter["flops"] += 2 * batch * height * width * out_channels * patch

    def linear_hook(module, inputs, output):
        n_in = module.in_features if isinstance(module, nn.Linear) else module.n_in
        counter["flops"] += 2 * output.shape[0] * n_in * output.shape[1]

    for module in model.modules():
        if isinstance(module, KANConv2dLayer):
            handles.append(module.register_forward_hook(kan_conv_hook))
        elif isinstance(module, (nn.Conv2d, SaKANFastConv2dLayer)):
            handles.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, (nn.Linear, SaKANLayer, KALayer)):
            handles.append(module.register_forward_hook(linear_hook))

    was_training = model.training
    model.eval()

    try:
        model(torch.rand(1, cfg.IN_CHANNELS, cfg.IMAGE_SIZE, cfg.IMAGE_SIZE, device=DEVICE))
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    return counter["flops"] / 1e9

# ============================================================
# RESULTS
# ============================================================

def save_results(results):
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)

    with RESULTS_FILE.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    fields = [
        "name", "lr", "parameters", "test_loss", "accuracy", "time_seconds",
        "best_val_accuracy", "conv_equivalent_gflops",
    ]

    with RESULTS_FILE.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()

        for result in results:
            writer.writerow({key: result.get(key) for key in fields})

# ============================================================
# RUN
# ============================================================

def main():
    sys.stdout = Logger(f"kan_resnet_{TIME}.log")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)
    if DEVICE == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("Data root:", DATA_ROOT.resolve())
    print(
        f"Batch size: {cfg.BATCH_SIZE}, epochs: {cfg.EPOCHS}, AdamW lr: ResNet={cfg.RESNET_LR or cfg.LR}, "
        f"KAN={cfg.KAN_LR or cfg.LR}, "
        f"warmup={cfg.WARMUP_EPOCHS} ep., grad clip={cfg.GRAD_CLIP_NORM}"
    )
    set_seed(cfg.SEED)

    train_dataset, val_dataset, class_to_idx = build_datasets()

    print("Train samples:", len(train_dataset))
    print("Val samples  :", len(val_dataset))
    print("Classes      :", len(class_to_idx))

    loader_options = {
        "batch_size": cfg.BATCH_SIZE,
        "num_workers": cfg.NUM_WORKERS,
        "pin_memory": cfg.PIN_MEMORY and DEVICE == "cuda",
        "persistent_workers": cfg.NUM_WORKERS > 0,
    }

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    model_specs = build_models(
        cfg.SEED, cfg.IN_CHANNELS, MODEL, KAN_MODEL, cfg.GRID_SIZE, cfg.SPLINE_ORDER,
        mode=cfg.COMPARISON, use_checkpoint=cfg.KAN_CHECKPOINT
    )

    results = []

    runs = []

    for name, builder in model_specs:
        lr_setting = cfg.RESNET_LR if name.startswith("ResNet") else cfg.KAN_LR
        lr_setting = cfg.LR if lr_setting is None else lr_setting

        for lr in (lr_setting if isinstance(lr_setting, (list, tuple)) else [lr_setting]):
            runs.append((f"{name}, lr={lr:g}", builder, lr))

    for name, builder, lr in runs:
        # Construct only the current model to keep memory usage low.
        model = builder().to(DEVICE)

        print()
        print("=" * 70)
        print(name)
        print("=" * 70)

        params = count_parameters(model)
        print("Total parameters:", params)

        gflops = estimate_operations(model)
        print(f"Conv-equivalent complexity: {gflops:.4f} GFLOPs")

        test_loss, test_accuracy, best_accuracy, elapsed, history = train_model(
            model, name, train_loader, val_loader, class_to_idx, lr
        )

        print()
        print("Results:")
        print(f"Test Loss     = {test_loss:.6f}")
        print(f"Test Accuracy = {test_accuracy:.2f}%")
        print(f"Time          = {elapsed:.2f} sec")

        results.append({
            "name": name,
            "lr": lr,
            "parameters": params,
            "test_loss": test_loss,
            "accuracy": test_accuracy,
            "time_seconds": elapsed,
            "best_val_accuracy": best_accuracy,
            "conv_equivalent_gflops": gflops,
            "history": history,
        })

        save_results(results)

        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # ============================================================
    # FINAL TABLE
    # ============================================================

    print()
    print()
    print("=" * 144)
    print("FINAL RESULTS")
    print("=" * 144)

    print(
        f"{'Model':80s}"
        f"{'Params':>12s}"
        f"{'GFLOPs':>10s}"
        f"{'Test Loss':>12s}"
        f"{'Accuracy':>10s}"
        f"{'Best':>9s}"
        f"{'Time':>10s}"
    )
    print("-" * 144)

    for r in results:
        print(
            f"{r['name']:80s}"
            f"{r['parameters']:12d}"
            f"{r['conv_equivalent_gflops']:10.3f}"
            f"{r['test_loss']:12.6f}"
            f"{r['accuracy']:9.2f}%"
            f"{r['best_val_accuracy']:8.2f}%"
            f"{r['time_seconds']:9.2f}s"
        )


if __name__ == "__main__":
    main()