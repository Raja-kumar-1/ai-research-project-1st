import torch


_MOTIF_A = torch.tensor([0.0, 0.8, 1.0, 0.2, -0.8, -1.0, 0.0])
_MOTIF_B = -_MOTIF_A


def generate_dataset(
    num_samples: int,
    sequence_length: int = 80,
    noise_std: float = 0.15,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate noisy sequences labeled by the order of two local motifs."""
    motif_length = len(_MOTIF_A)
    if num_samples < 2:
        raise ValueError("num_samples must be at least 2")
    if sequence_length < 2 * motif_length + 8:
        raise ValueError("sequence_length must be at least 22")
    if noise_std < 0:
        raise ValueError("noise_std must not be negative")

    generator = torch.Generator().manual_seed(seed)
    half_length = sequence_length // 2
    labels = torch.arange(num_samples, dtype=torch.long) % 2
    labels = labels[torch.randperm(num_samples, generator=generator)]
    sequences = torch.randn(
        num_samples, sequence_length, generator=generator
    ) * noise_std

    for index, label in enumerate(labels.tolist()):
        first_start = torch.randint(
            2, half_length - motif_length, (1,), generator=generator
        ).item()
        second_start = torch.randint(
            half_length,
            sequence_length - motif_length - 1,
            (1,),
            generator=generator,
        ).item()
        first_motif, second_motif = (
            (_MOTIF_A, _MOTIF_B) if label == 0 else (_MOTIF_B, _MOTIF_A)
        )
        sequences[index, first_start : first_start + motif_length] += first_motif
        sequences[index, second_start : second_start + motif_length] += second_motif

    return sequences, labels
