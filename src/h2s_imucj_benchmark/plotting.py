from pathlib import Path

import matplotlib.pyplot as plt


def plot_energy_comparison(
    results: list[dict],
    output_dir: Path,
    molecule_key: str,
    shots: int,
) -> tuple[Path, Path, Path]:
    if len(results) != 2:
        raise ValueError(f"Expected results for two backends, received {len(results)}")
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = [result["backend"]["display_name"] for result in results]
    colors = [
        {"fake_fez": "#F18F01", "fake_nighthawk": "#2E86AB"}[
            result["backend"]["key"]
        ]
        for result in results
    ]
    sqd_energies = [result["energies"]["sqd_energy_hartree"] for result in results]
    energy_stds = [result["energies"]["std_sqd_energy_hartree"] for result in results]
    casci_energies = [result["energies"]["casci_energy_hartree"] for result in results]
    errors = [result["energies"]["absolute_error_kcal_mol"] for result in results]
    error_stds = [
        result["energies"]["std_sqd_energy_kcal_mol"] for result in results
    ]
    formula = results[0]["molecule"]["formula"]

    energy_path = output_dir / f"{molecule_key.lower()}_sqd_energy_comparison_{shots}_shots.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    positions = range(len(labels))
    for position, label, energy, std, color in zip(
        positions, labels, sqd_energies, energy_stds, colors
    ):
        ax.errorbar(
            position,
            energy,
            yerr=std,
            label=f"SQD mean ± batch SD · {label}",
            color=color,
            marker="o",
            markersize=8,
            capsize=5,
            zorder=3,
        )
    ax.axhline(casci_energies[0], color="black", linestyle="--", label="CASCI reference")
    ax.set_xticks(list(positions), labels)
    ax.set_ylabel("Energy (Hartree)")
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.set_title(f"{formula}: SQD energy by fake backend")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    for x, energy in enumerate(sqd_energies):
        ax.annotate(f"{energy:.8f}", (x, energy), xytext=(0, 9), textcoords="offset points", ha="center")
    fig.tight_layout()
    fig.savefig(energy_path, dpi=180)
    plt.close(fig)

    error_path = output_dir / f"{molecule_key.lower()}_sqd_error_comparison_{shots}_shots.png"
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, errors, color=colors)
    ax.set_ylabel("Absolute error of mean energy (kcal/mol)")
    ax.set_title(f"{formula}: mean SQD error relative to CASCI")
    ax.grid(axis="y", alpha=0.25)
    ax.bar_label(
        bars,
        labels=[
            f"{error:.3f}\n± {std:.3f} batch SD"
            for error, std in zip(errors, error_stds)
        ],
        padding=3,
    )
    ax.set_ylim(0, max(error + std for error, std in zip(errors, error_stds)) * 1.25)
    fig.tight_layout()
    fig.savefig(error_path, dpi=180)
    plt.close(fig)

    quality_path = output_dir / f"{molecule_key.lower()}_sqd_sample_quality_{shots}_shots.png"
    sample_quality = [result["sample_quality"] for result in results]
    valid_fractions = [
        quality["valid_particle_fraction"] * 100 for quality in sample_quality
    ]
    raw_unique = [quality["unique_bitstrings"] for quality in sample_quality]
    valid_unique = [
        quality["valid_unique_bitstrings"] for quality in sample_quality
    ]
    raw_errors = [
        quality["raw_postselected_error_kcal_mol"] for quality in sample_quality
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].bar(labels, valid_fractions, color=colors)
    axes[0].set_ylabel("Valid raw shots (%)")
    axes[0].set_title("Particle-sector preservation")
    axes[0].set_ylim(0, 100)
    axes[0].bar_label(
        axes[0].containers[0], labels=[f"{value:.1f}%" for value in valid_fractions]
    )

    positions = list(range(len(labels)))
    axes[1].bar(
        [position - 0.18 for position in positions],
        raw_unique,
        width=0.36,
        color=colors,
        label="All unique",
    )
    axes[1].bar(
        [position + 0.18 for position in positions],
        valid_unique,
        width=0.36,
        color=colors,
        alpha=0.5,
        label="Particle-valid",
    )
    axes[1].set_xticks(positions, labels)
    axes[1].set_ylabel("Unique measured bitstrings")
    axes[1].set_title("Raw bitstring diversity")
    axes[1].legend()

    raw_bars = axes[2].bar(labels, raw_errors, color=colors)
    axes[2].set_ylabel("Absolute error (kcal/mol)")
    axes[2].set_title("Top-probability raw-sector subset")
    axes[2].bar_label(raw_bars, fmt="%.3f")

    for axis in axes:
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle(f"{formula}: raw quantum sample quality")
    fig.tight_layout()
    fig.savefig(quality_path, dpi=180)
    plt.close(fig)

    return energy_path, error_path, quality_path
