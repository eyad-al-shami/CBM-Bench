"""Simple DINO and AnyUp helpers shared by visual metrics."""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F


def load_anyup(
    device: str,
    anyup_repo_or_dir: str | None = None,
) -> torch.nn.Module:
    """Load AnyUp from its GitHub repository or a local directory."""
    if anyup_repo_or_dir is None:
        repository = "wimmerth/anyup"
        source = "github"
    else:
        repository = anyup_repo_or_dir
        source = "local" if os.path.isdir(repository) else "github"

    return torch.hub.load(
        repository,
        "anyup",
        source=source,
        trust_repo=True,
        verbose=False,
        pretrained=True,
        use_natten=False,
        device=device,
    ).to(device).eval()


def load_dino_and_anyup(
    dino_model_id: str,
    device: torch.device,
    anyup_repo_or_dir: str | None,
    local_files_only: bool,
    dtype: torch.dtype | None,
) -> tuple[torch.nn.Module, torch.nn.Module]:
    """Load DINO and AnyUp on the requested device and in evaluation mode."""
    from transformers import AutoModel

    print(f"Loading DINO model: {dino_model_id}")
    dino = AutoModel.from_pretrained(
        dino_model_id,
        local_files_only=local_files_only,
    )
    dino = dino.to(device).eval()

    print("Loading AnyUp model")
    upsampler = load_anyup(
        device=str(device),
        anyup_repo_or_dir=anyup_repo_or_dir,
    )

    if dtype is not None:
        dino = dino.to(dtype=dtype)
        upsampler = upsampler.to(dtype=dtype)

    return dino, upsampler


def resize_images_to_224(images: torch.Tensor) -> torch.Tensor:
    """Resize an image batch to 224 by 224 pixels when necessary."""
    if tuple(images.shape[-2:]) == (224, 224):
        return images
    return F.interpolate(
        images,
        size=(224, 224),
        mode="bilinear",
        align_corners=False,
    )


@torch.no_grad()
def extract_upsampled_dino_features(
    dino: torch.nn.Module,
    upsampler: torch.nn.Module,
    images: torch.Tensor,
    anyup_q_chunk_size: int,
) -> torch.Tensor:
    """Return AnyUp-upsampled DINO features shaped ``[B, D, 224, 224]``."""
    dino_output = dino(pixel_values=images)
    tokens = dino_output.last_hidden_state

    num_register_tokens = int(getattr(dino.config, "num_register_tokens", 0))
    patch_tokens = tokens[:, 1 + num_register_tokens :, :]
    batch_size, num_patches, hidden_dim = patch_tokens.shape

    grid_size = int(num_patches**0.5)
    if grid_size * grid_size != num_patches:
        raise ValueError(
            f"Expected a square DINO token grid, got {num_patches} patch tokens."
        )

    low_resolution_features = patch_tokens.reshape(
        batch_size,
        grid_size,
        grid_size,
        hidden_dim,
    )
    low_resolution_features = low_resolution_features.permute(0, 3, 1, 2).contiguous()

    return upsampler(
        images,
        low_resolution_features,
        output_size=(224, 224),
        q_chunk_size=int(anyup_q_chunk_size),
    )
