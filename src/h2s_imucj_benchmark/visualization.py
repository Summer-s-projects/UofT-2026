from pathlib import Path

import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.visualization import plot_circuit_layout


def render_circuit_views(circuit: QuantumCircuit) -> dict[str, object]:
    circuit_views = {
        "logical_full_blocks": circuit,
        "decomposed_one_level": circuit.decompose(reps=1),
        "decomposed_two_levels": circuit.decompose(reps=2),
    }
    return {
        view_name: view_circuit.draw(output="mpl", fold=-1)
        for view_name, view_circuit in circuit_views.items()
    }


def save_circuit_views(
    circuit: QuantumCircuit,
    output_dir: Path,
    molecule_key: str,
    figures: dict[str, object] | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = figures or render_circuit_views(circuit)
    image_paths = {}
    for view_name, figure in figures.items():
        image_path = output_dir / f"{molecule_key.lower()}_{view_name}_before_transpilation.png"
        figure.savefig(image_path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        image_paths[view_name] = image_path
    return image_paths


def save_backend_layout(
    isa_circuit: QuantumCircuit,
    backend,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure = plot_circuit_layout(isa_circuit, backend)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output_path
