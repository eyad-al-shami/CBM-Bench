import json
from pathlib import Path

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.utils.data import DataLoader, TensorDataset

from src.CBM_benchmark.benchmarks.unsupervised_common import to_tensor


CONFIGS_ROOT = Path(__file__).resolve().parents[2] / "configs"


@hydra.main(config_path=str(CONFIGS_ROOT), config_name="config.yaml", version_base=None)
def main(cfg: DictConfig) -> None:
    """Train and save a linear probe using ``cfg.unsupervised_linear_probe``."""
    probe_cfg = cfg.unsupervised_linear_probe
    if probe_cfg.activations_path is None or str(probe_cfg.activations_path).strip() == "":
        raise ValueError("unsupervised_linear_probe.activations_path must be provided.")
    if probe_cfg.output_dir is None or str(probe_cfg.output_dir).strip() == "":
        raise ValueError("unsupervised_linear_probe.output_dir must be provided.")

    activations_path = Path(str(probe_cfg.activations_path)).expanduser()
    output_dir = Path(str(probe_cfg.output_dir)).expanduser()

    if not activations_path.exists():
        raise FileNotFoundError(f"Activation file does not exist: {activations_path}")

    manifest_path = activations_path.with_name(f"{activations_path.stem}-manifest.json")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Activation manifest does not exist: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    required_manifest_keys = {"model_name", "dataset_name", "num_classes"}
    missing_manifest_keys = required_manifest_keys.difference(manifest)
    if missing_manifest_keys:
        raise KeyError(f"Activation manifest is missing keys: {sorted(missing_manifest_keys)}")

    model_name = str(manifest["model_name"])
    dataset_name = str(manifest["dataset_name"])
    num_classes = int(manifest["num_classes"])

    epochs = int(probe_cfg.epochs)
    batch_size = int(probe_cfg.batch_size)
    lr = float(probe_cfg.lr)
    weight_decay = float(probe_cfg.weight_decay)
    seed = int(probe_cfg.seed)
    device = str(probe_cfg.device)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    payload = torch.load(str(activations_path), map_location="cpu")
    if not isinstance(payload, dict):
        raise TypeError("Expected activation file to contain a dict payload.")

    if "concept_scores" not in payload:
        raise KeyError("Activation payload is missing key 'concept_scores'.")

    if "class_labels" not in payload or payload["class_labels"] is None:
        raise KeyError(
            "Activation payload is missing key 'class_labels'. "
            "This script expects labels in the .pt file."
        )

    x_all = to_tensor(payload["concept_scores"], "concept_scores").float()
    y_all = to_tensor(payload["class_labels"], "class_labels").long().view(-1)

    if x_all.dim() != 2:
        raise ValueError(f"Expected concept_scores shape [N, C], got {tuple(x_all.shape)}.")

    if x_all.shape[0] != y_all.shape[0]:
        raise ValueError(
            f"Number of samples mismatch: concept_scores={x_all.shape[0]}, labels={y_all.shape[0]}."
        )

    num_samples, in_features = int(x_all.shape[0]), int(x_all.shape[1])

    dataset = TensorDataset(x_all, y_all)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available() and device.startswith("cuda"),
    )

    model = nn.Linear(in_features, num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    loss_history: list[float] = []
    acc_history: list[float] = []

    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        seen = 0

        for xb, yb in dataloader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            batch_size_now = int(xb.shape[0])
            running_loss += float(loss.item()) * batch_size_now
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            seen += batch_size_now

        epoch_loss = running_loss / max(seen, 1)
        epoch_acc = correct / max(seen, 1)
        loss_history.append(epoch_loss)
        acc_history.append(epoch_acc)
        print(f"epoch {epoch + 1:03d}/{epochs:03d} | loss={epoch_loss:.6f} | acc={epoch_acc:.4f}")

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / f"{model_name}-{dataset_name}-linear_probe.pt"

    checkpoint = {
        "state_dict": model.cpu().state_dict(),
        "in_features": in_features,
        "num_classes": num_classes,
        "model_name": model_name,
        "dataset_name": dataset_name,
        "activations_path": str(activations_path),
        "manifest_path": str(manifest_path),
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "seed": seed,
        "num_samples": num_samples,
        "loss_history": loss_history,
        "acc_history": acc_history,
    }
    torch.save(checkpoint, ckpt_path)

    print(f"Saved linear probe checkpoint to: {ckpt_path}")


if __name__ == "__main__":
    main()
