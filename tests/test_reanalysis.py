import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from h2s_imucj_benchmark.config import BenchmarkConfig
from h2s_imucj_benchmark.persistence import read_result_json, write_result_json
from h2s_imucj_benchmark.reanalysis import recompute_saved_run


class SavedRunReanalysisTests(unittest.TestCase):
    def test_recomputes_from_saved_counts_and_preserves_original_analysis(self):
        config = BenchmarkConfig(molecule="H2", shots=10)
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory)
            result_path = run_dir / "results" / "fake_fez.json"
            manifest_path = run_dir / "run_manifest.json"
            write_result_json(
                result_path,
                {
                    "backend": {"key": "fake_fez", "display_name": "Fake FEZ"},
                    "molecule": {"formula": "H2"},
                    "counts": {"0101": 10},
                    "energies": {"sqd_energy_hartree": -0.5},
                    "sqd_configuration": {"samples_per_batch": 100},
                    "timing_seconds": {"sqd_postprocessing": 1.0},
                },
            )
            write_result_json(
                manifest_path,
                {
                    "status": "completed",
                    "configuration": config.to_dict(),
                    "result_files": ["results/fake_fez.json"],
                },
            )
            sqd_result = {
                "energies": {
                    "sqd_energy_hartree": -0.4,
                    "casci_energy_hartree": -0.6,
                    "absolute_error_kcal_mol": 125.5,
                    "std_sqd_energy_hartree": 0.01,
                    "std_sqd_energy_kcal_mol": 6.2,
                },
                "sample_quality": {
                    "valid_particle_fraction": 1.0,
                    "unique_bitstrings": 1,
                    "valid_unique_bitstrings": 1,
                    "raw_postselected_error_kcal_mol": 120.0,
                },
                "sqd_configuration": {
                    "effective_samples_per_batch": 2,
                    "single_spin_configuration_space": 2,
                },
                "sqd_postprocessing_seconds": 2.0,
            }
            fake_figure = run_dir.resolve() / "figures" / "comparison.png"

            with (
                patch(
                    "h2s_imucj_benchmark.reanalysis.build_molecular_problem",
                    return_value=object(),
                ),
                patch(
                    "h2s_imucj_benchmark.reanalysis.run_sqd",
                    return_value=sqd_result,
                ) as run_sqd_mock,
                patch(
                    "h2s_imucj_benchmark.reanalysis.plot_energy_comparison",
                    return_value=(fake_figure,),
                ),
            ):
                recompute_saved_run(run_dir)

            run_sqd_mock.assert_called_once()
            updated_result = read_result_json(result_path)
            self.assertEqual(updated_result["counts"], {"0101": 10})
            self.assertEqual(updated_result["energies"], sqd_result["energies"])
            self.assertEqual(
                updated_result["original_sqd_analysis"]["energies"],
                {"sqd_energy_hartree": -0.5},
            )
            self.assertFalse(updated_result["sqd_analysis"]["aer_sampling_performed"])

            updated_manifest = read_result_json(manifest_path)
            self.assertEqual(
                updated_manifest["figures"], ["figures/comparison.png"]
            )
            self.assertFalse(
                updated_manifest["sqd_reanalysis"]["aer_sampling_performed"]
            )


if __name__ == "__main__":
    unittest.main()
