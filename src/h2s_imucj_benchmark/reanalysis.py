from datetime import datetime, timezone
from pathlib import Path

from .chemistry import build_molecular_problem
from .config import BenchmarkConfig
from .persistence import read_result_json, write_result_json
from .plotting import plot_energy_comparison
from .sqd import run_sqd


def recompute_saved_run(run_dir: Path) -> dict:
    run_dir = run_dir.expanduser().resolve()
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run manifest not found: {manifest_path}")

    manifest = read_result_json(manifest_path)
    if manifest.get("status") != "completed":
        raise ValueError(f"Cannot reanalyze run with status {manifest.get('status')!r}")

    config = BenchmarkConfig(**manifest["configuration"])
    problem = build_molecular_problem(config, include_circuit=False)
    result_paths = manifest.get("result_files")
    if not result_paths:
        raise ValueError(f"Run manifest has no result_files: {manifest_path}")

    results = []
    timestamp = datetime.now(timezone.utc).isoformat()
    for relative_path in result_paths:
        result_path = run_dir / relative_path
        result = read_result_json(result_path)
        counts = result.get("counts")
        if not isinstance(counts, dict) or not counts:
            raise ValueError(f"Saved result has no measurement counts: {result_path}")

        sqd_result = run_sqd(counts, problem, config)
        result.setdefault(
            "original_sqd_analysis",
            {
                "method": "original saved SQD analysis",
                "energies": result.get("energies"),
                "sample_quality": result.get("sample_quality"),
                "sqd_configuration": result.get("sqd_configuration"),
                "timing_seconds": {
                    "sqd_postprocessing": result.get("timing_seconds", {}).get(
                        "sqd_postprocessing"
                    )
                },
            },
        )
        result["energies"] = sqd_result["energies"]
        result["sample_quality"] = sqd_result["sample_quality"]
        result.setdefault("sqd_configuration", {}).update(
            sqd_result["sqd_configuration"]
        )
        result["sqd_analysis"] = {
            "method": "mean of final-iteration batch energies",
            "recomputed_at_utc": timestamp,
            "aer_sampling_performed": False,
            "circuit_rebuilt": False,
            "source": "saved raw counts from the original circuit",
        }
        result.setdefault("timing_seconds", {})[
            "sqd_postprocessing"
        ] = sqd_result["sqd_postprocessing_seconds"]
        write_result_json(result_path, result)
        results.append(result)

    figure_paths = plot_energy_comparison(
        results,
        run_dir / "figures",
        config.molecule,
        config.shots,
    )
    manifest["figures"] = [
        str(path.relative_to(run_dir)) for path in figure_paths
    ]
    manifest["sqd_reanalysis"] = {
        "method": "mean of final-iteration batch energies",
        "recomputed_at_utc": timestamp,
        "aer_sampling_performed": False,
        "circuit_rebuilt": False,
        "source_counts_preserved": True,
        "effective_samples_per_batch": results[0]["sqd_configuration"][
            "effective_samples_per_batch"
        ],
    }
    write_result_json(manifest_path, manifest)
    print(f"Recomputed SQD from saved counts: {run_dir}", flush=True)
    return {
        "run_directory": str(run_dir),
        "results": results,
        "figures": [str(path) for path in figure_paths],
    }
