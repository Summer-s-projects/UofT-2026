import argparse
import importlib.metadata
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import ffsim
import numpy as np
import qiskit

from .backends import BACKENDS, create_fake_backend
from .chemistry import MolecularProblem, build_molecular_problem, geometry_source
from .config import BenchmarkConfig
from .geometry import MOLECULES, get_molecule_spec
from .persistence import write_result_json
from .plotting import plot_energy_comparison
from .sqd import run_sqd
from .visualization import save_backend_layout, save_circuit_views


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results"


def _experiment_id(config: BenchmarkConfig, run_id: str) -> str:
    return (
        f"{config.molecule.lower()}-{config.basis.lower()}-natural-orbitals-"
        f"im-ucj-sqd-{config.shots}-shots-{run_id}"
    )


def _circuit_metrics(circuit) -> dict:
    return {
        "transpiled_qubits": int(circuit.num_qubits),
        "depth": int(circuit.depth()),
        "total_gates": int(circuit.size()),
        "non_local_gates": int(circuit.num_nonlocal_gates()),
        "swap_count": int(circuit.count_ops().get("swap", 0)),
        "gate_breakdown": {
            str(name): int(count) for name, count in circuit.count_ops().items()
        },
    }


def _run_backend(
    problem: MolecularProblem,
    backend_spec,
    config: BenchmarkConfig,
    run_id: str,
    run_dir: Path,
    circuit_views: dict[str, Path],
) -> dict:
    from qiskit_aer import AerSimulator

    if problem.circuit is None:
        raise ValueError("A circuit is required to run backend sampling")
    backend = create_fake_backend(backend_spec.key)
    print(f"Transpiling {problem.formula} for {backend_spec.display_name}...", flush=True)
    pass_manager, _ = ffsim.qiskit.generate_lucj_pass_manager(
        backend=backend,
        norb=problem.num_orbitals,
        connectivity=backend_spec.connectivity,
        interaction_pairs=problem.interaction_pairs,
        optimization_level=3,
    )
    isa_circuit = pass_manager.run(problem.circuit)
    metrics = _circuit_metrics(isa_circuit)

    layout_path = save_backend_layout(
        isa_circuit,
        backend,
        run_dir / "layouts" / f"{problem.molecule_key.lower()}_{backend_spec.key}.png",
    )
    print(f"Sampling {config.shots} shots on {backend_spec.display_name}...", flush=True)
    simulator = AerSimulator.from_backend(backend)
    simulation_start = time.perf_counter()
    job = simulator.run(
        isa_circuit,
        shots=config.shots,
        seed_simulator=config.simulator_seed,
    )
    counts = job.result().get_counts(0)
    simulation_seconds = time.perf_counter() - simulation_start

    print(f"Running SQD for {backend_spec.display_name}...", flush=True)
    sqd_results = run_sqd(counts, problem, config)
    spec = get_molecule_spec(config.molecule)
    timestamp = datetime.now(timezone.utc).isoformat()
    relative_circuit_views = {
        key: str(path.relative_to(run_dir)) for key, path in circuit_views.items()
    }
    return {
        "schema_version": 1,
        "run_id": run_id,
        "experiment_id": _experiment_id(config, run_id),
        "run_timestamp_utc": timestamp,
        "run_directory": run_dir.name,
        "backend": {
            "key": backend_spec.key,
            "display_name": backend_spec.display_name,
            "connectivity": backend_spec.connectivity,
            "provider_type": "local fake backend",
            "simulator": "Qiskit AerSimulator.from_backend",
        },
        "molecule": {
            "key": problem.molecule_key,
            "formula": problem.formula,
            "basis": config.basis,
            "charge": spec.charge,
            "spin": spec.spin,
            "geometry_file": f"data/{problem.geometry_file}",
            "geometry_source": geometry_source(config),
            "geometry_angstrom": [
                {"element": element, "coordinates": list(coordinates)}
                for element, coordinates in problem.geometry
            ],
            "natural_orbital_occupations": [
                float(value) for value in problem.natural_occupations
            ],
            "spatial_orbitals": int(problem.num_orbitals),
            "electrons_alpha_beta": list(problem.num_electrons),
        },
        "ansatz": {
            "name": "Im-uCJ",
            "layers": 1,
            "hartree_fock_initial_state": True,
            "interaction_pair_policy": (
                "Common heavy-hex-compatible local pairs for both backends"
            ),
            "interaction_pairs": {
                "same_spin": [list(pair) for pair in problem.interaction_pairs[0]],
                "opposite_spin": [
                    list(pair) for pair in problem.interaction_pairs[1]
                ],
            },
        },
        "sampling": {
            "shots": int(config.shots),
            "simulator_seed": int(config.simulator_seed),
            "measurement_count": int(sum(counts.values())),
        },
        "sqd_configuration": {
            "seed": int(config.sqd_seed),
            "iterations": int(config.iterations),
            "batches": int(config.batches),
            "samples_per_batch": int(config.samples_per_batch),
            **sqd_results["sqd_configuration"],
        },
        "energies": sqd_results["energies"],
        "sample_quality": sqd_results["sample_quality"],
        "sqd_analysis": {
            "primary_energy_estimator": "mean of final-iteration batch energies",
            "raw_postselection": (
                "Top-probability raw bitstrings in the valid particle sector; "
                "configuration recovery is not applied"
            ),
        },
        "timing_seconds": {
            "aer_sampling": float(simulation_seconds),
            "sqd_postprocessing": sqd_results["sqd_postprocessing_seconds"],
        },
        "circuit_metrics": metrics,
        "artifacts": {
            "circuit_views": relative_circuit_views,
            "qubit_layout": str(layout_path.relative_to(run_dir)),
        },
        "counts": {
            str(bitstring): int(count)
            for bitstring, count in sorted(counts.items())
        },
        "reproducibility": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "qiskit": qiskit.__version__,
            "ffsim": importlib.metadata.version("ffsim"),
            "note": "Synthetic fake-backend simulation; not a measurement from a physical IBM QPU.",
        },
    }


def run_benchmark(
    config: BenchmarkConfig | None = None,
    problem: MolecularProblem | None = None,
    circuit_figures: dict[str, object] | None = None,
) -> dict:
    config = config or BenchmarkConfig()
    if problem is not None and problem.molecule_key != config.molecule:
        raise ValueError(
            f"Prepared problem is for {problem.molecule_key}, not {config.molecule}"
        )
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_id = f"{config.molecule.lower()}-im-ucj-{config.shots}shots-{timestamp}-{uuid4().hex[:8]}"
    run_dir = RESULTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    manifest_path = run_dir / "run_manifest.json"
    manifest = {
        "run_id": run_id,
        "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": config.to_dict(),
        "ansatz": {
            "name": "Im-uCJ",
            "interaction_pair_policy": (
                "Common heavy-hex-compatible local pairs for both backends"
            ),
        },
        "backends": [
            {
                "key": backend.key,
                "display_name": backend.display_name,
                "connectivity": backend.connectivity,
            }
            for backend in BACKENDS
        ],
    }
    write_result_json(manifest_path, manifest)

    try:
        if problem is None:
            print(
                f"Building {config.molecule} with STO-3G and MP2 natural orbitals...",
                flush=True,
            )
            problem = build_molecular_problem(config)
        if problem.circuit is None:
            raise ValueError("A circuit is required to run the benchmark")
        manifest["ansatz"]["interaction_pairs"] = {
            "same_spin": [
                list(pair) for pair in problem.interaction_pairs[0]
            ],
            "opposite_spin": [
                list(pair) for pair in problem.interaction_pairs[1]
            ],
        }
        write_result_json(manifest_path, manifest)
        circuit_views = save_circuit_views(
            problem.circuit,
            run_dir / "circuits",
            problem.molecule_key,
            figures=circuit_figures,
        )

        results = []
        result_paths = []
        for backend_spec in BACKENDS:
            result = _run_backend(
                problem,
                backend_spec,
                config,
                run_id,
                run_dir,
                circuit_views,
            )
            result_path = run_dir / "results" / f"{backend_spec.key}.json"
            write_result_json(result_path, result)
            results.append(result)
            result_paths.append(str(result_path.relative_to(run_dir)))
            print(f"Saved {result_path}", flush=True)

        figure_paths = plot_energy_comparison(
            results,
            run_dir / "figures",
            config.molecule,
            config.shots,
        )
        manifest.update(
            {
                "status": "completed",
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "result_files": result_paths,
                "circuit_views": {
                    key: str(path.relative_to(run_dir))
                    for key, path in circuit_views.items()
                },
                "figures": [
                    str(path.relative_to(run_dir)) for path in figure_paths
                ],
                "qubit_layouts": [
                    result["artifacts"]["qubit_layout"] for result in results
                ],
            }
        )
        write_result_json(manifest_path, manifest)
        print(f"Run complete: {run_dir}", flush=True)
        return {
            "run_id": run_id,
            "run_directory": str(run_dir),
            "results": results,
            "circuit_views": {
                key: str(path) for key, path in circuit_views.items()
            },
            "figures": [str(path) for path in figure_paths],
            "qubit_layouts": [
                str(run_dir / result["artifacts"]["qubit_layout"])
                for result in results
            ],
        }
    except Exception as error:
        manifest.update(
            {
                "status": "failed",
                "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
        )
        write_result_json(manifest_path, manifest)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run one selected molecule on local Fake FEZ and Fake Nighthawk."
    )
    parser.add_argument(
        "--molecule",
        choices=tuple(MOLECULES),
        default="H2",
        help="One molecule per run; choose from H2, LiH, BeH2, H2O, H2S.",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=10,
        help="Shots per backend (default: 10 for a smoke test).",
    )
    parser.add_argument(
        "--recompute-sqd",
        type=Path,
        metavar="RUN_DIR",
        help=(
            "Recompute SQD and regenerate figures from saved counts in RUN_DIR; "
            "does not run Aer or rebuild circuits"
        ),
    )
    args = parser.parse_args()
    if args.recompute_sqd is not None:
        from .reanalysis import recompute_saved_run

        recompute_saved_run(args.recompute_sqd)
        return
    run_benchmark(config=BenchmarkConfig(molecule=args.molecule, shots=args.shots))


if __name__ == "__main__":
    main()
