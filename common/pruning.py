import math
import torch
import numpy as np

from common.layers.kanele import KANELEEdgeLayer

def kanele_layers(model):
    return [
        module
        for module in model.modules()
        if isinstance(module, KANELEEdgeLayer)
    ]

def count_kanele_connections(model):
    layers = kanele_layers(model)

    active = sum(int(layer.connection_mask.sum().item()) for layer in layers)
    total = sum(layer.connection_mask.numel() for layer in layers)

    return active, total

@torch.no_grad()
def prune_connections(layer, scores, target_sparsity):
    """
    Prune the lowest-scored active connections of one layer until
    ceil(total * (1 - target_sparsity)) connections remain active.

    The last active connection of an output is never removed, and a
    pruned connection is never restored.
    """

    if target_sparsity <= 0:
        return 0

    active = layer.connection_mask.detach().cpu().numpy() > 0.5

    total = active.size
    desired_active = max(
        layer.n_out,
        int(math.ceil(total * (1.0 - target_sparsity)))
    )
    active_count = int(active.sum())

    if active_count <= desired_active:
        return 0

    # Least important connections first.
    order = np.argsort(
        scores.detach().cpu().numpy().ravel(),
        kind="stable"
    )
    row_counts = active.sum(axis=1)
    removed = 0

    for flat_index in order:
        if active_count <= desired_active:
            break

        out_index, in_index = divmod(int(flat_index), layer.n_in)

        if not active[out_index, in_index]:
            continue

        if row_counts[out_index] <= 1:
            continue

        active[out_index, in_index] = False
        row_counts[out_index] -= 1
        active_count -= 1
        removed += 1

    layer.connection_mask.copy_(
        torch.as_tensor(
            active,
            dtype=layer.connection_mask.dtype,
            device=layer.connection_mask.device
        )
    )

    return removed

@torch.no_grad()
def update_kanele_pruning(model, 
                          calibration_images, 
                          target_sparsity,
                          batch_size
    ):
    """
    Score every connection on the calibration images (inputs seen by each
    layer with the current masks) and update the masks of all layers.
    """

    layers = kanele_layers(model)
    device = next(model.parameters()).device
    was_training = model.training

    model.eval()

    for layer in layers:
        layer.begin_pruning_stats()

    try:
        for start in range(0, len(calibration_images), batch_size):
            model(calibration_images[start:start + batch_size].to(device))

        removed = 0

        for layer in layers:
            removed += prune_connections(
                layer,
                layer.connection_scores(),
                target_sparsity
            )
    finally:
        for layer in layers:
            layer.end_pruning_stats()

        model.train(was_training)

    return removed

def make_kanele_epoch_end(
    model,
    calibration,
    train_dataset,
    target_sparsity,
    pruning_start_epoch,
    epochs,
    batch_size
):
    """
    Return an epoch-end hook that prunes the KANELÉ model.

    From `pruning_start_epoch`, the target sparsity grows linearly and
    reaches `target_sparsity` at epoch `epochs`. Connections are scored on
    the first `calibration` images of `train_dataset`.
    """

    # Fixed calibration images, loaded once. A tensor is used instead of a
    # DataLoader, so that calibration does not consume the global RNG.
    count = min(calibration, len(train_dataset))
    calibration_images = torch.stack(
        [train_dataset[i][0] for i in range(count)]
    )

    def epoch_end(epoch):
        if target_sparsity <= 0 or epoch < pruning_start_epoch:
            return

        progress = (epoch - pruning_start_epoch + 1) / max(epochs - pruning_start_epoch + 1, 1)
        sparsity = target_sparsity * min(progress, 1.0)

        removed = update_kanele_pruning(model, calibration_images, sparsity, batch_size)
        active, total = count_kanele_connections(model)

        if epoch == 1 or epoch % 2 == 0:
            print(f"pruning: target_sparsity={100.0 * sparsity:.1f}% "
                f"active_connections={active}/{total} "
                f"newly_pruned={removed}"
            )

    return epoch_end

def make_kanele_step_end(
    model,
    calibration,
    train_dataset,
    target_sparsity,
    pruning_start_step,
    steps,
    batch_size,
    updates
):
    """
    Return a step-end hook that prunes the KANELÉ model by optimizer steps.

    The hook is called after every optimizer step with the 1-based global
    step number. Pruning is done `updates` times, evenly spread from step
    `pruning_start_step` to the last step `steps`; the target sparsity grows
    linearly and reaches `target_sparsity` at the last step. Connections are
    scored on the first `calibration` images of `train_dataset`.
    """

    count = min(calibration, len(train_dataset))
    calibration_images = torch.stack(
        [train_dataset[i][0] for i in range(count)]
    )

    schedule = {}

    if target_sparsity > 0 and pruning_start_step <= steps:
        for k in range(updates):
            step = pruning_start_step + int(round(k * (steps - pruning_start_step) / max(updates - 1, 1)))
            schedule[step] = target_sparsity * (k + 1) / updates

    def step_end(step):
        if step not in schedule:
            return

        removed = update_kanele_pruning(model, calibration_images, schedule[step], batch_size)
        active, total = count_kanele_connections(model)

        print(f"  pruning at step {step}: target_sparsity={100.0 * schedule[step]:.1f}% "
            f"active_connections={active}/{total} "
            f"newly_pruned={removed}",
            flush=True
        )

    return step_end