import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from h2s_imucj_benchmark.chemistry import _common_local_interaction_pairs
from h2s_imucj_benchmark.config import BenchmarkConfig
from h2s_imucj_benchmark.sqd import HARTREE_TO_KCAL_MOL, run_sqd


class SqdAnalysisTests(unittest.TestCase):
    def test_batch_size_is_capped_by_single_spin_configuration_space(self):
        config = BenchmarkConfig(samples_per_batch=100)

        self.assertEqual(config.effective_samples_per_batch(11, 9), 13)
        self.assertEqual(config.effective_samples_per_batch(2, 1), 2)
        self.assertEqual(config.effective_samples_per_batch(3, 0), 1)

    def test_local_pairs_are_common_heavy_hex_compatible_pairs(self):
        same_spin, opposite_spin = _common_local_interaction_pairs(11)

        self.assertEqual(same_spin, [(i, i + 1) for i in range(10)])
        self.assertEqual(opposite_spin, [(0, 0), (4, 4), (8, 8)])

    def test_reports_raw_quality_and_final_batch_statistics(self):
        config = BenchmarkConfig(
            molecule="H2",
            shots=10,
            iterations=1,
            batches=2,
            samples_per_batch=100,
        )
        problem = SimpleNamespace(
            num_orbitals=2,
            num_electrons=(1, 1),
            one_body=np.eye(2),
            two_body=np.zeros((2, 2, 2, 2)),
            core_energy=0.3,
            casci_energy=-1.0,
        )
        occupancies = (np.array([0.5, 0.5]), np.array([0.5, 0.5]))
        counts = {"0101": 4, "1010": 3, "0000": 1, "1111": 2}

        with patch(
            "h2s_imucj_benchmark.sqd.solve_fermion",
            side_effect=[
                (-2.0, None, occupancies, 0.0),
                (-1.0, None, occupancies, 0.0),
                (-0.5, None, occupancies, 0.0),
            ],
        ):
            result = run_sqd(counts, problem, config)

        self.assertAlmostEqual(
            result["sample_quality"]["valid_particle_fraction"], 0.7
        )
        self.assertEqual(result["sample_quality"]["valid_particle_shots"], 7)
        self.assertEqual(result["sample_quality"]["unique_bitstrings"], 4)
        self.assertEqual(result["sample_quality"]["valid_unique_bitstrings"], 2)
        self.assertEqual(
            result["sample_quality"]["raw_postselected_energy_hartree"], -1.7
        )
        self.assertEqual(result["energies"]["sqd_energy_hartree"], -0.45)
        self.assertEqual(result["energies"]["min_sqd_energy_hartree"], -0.7)
        self.assertAlmostEqual(result["energies"]["std_sqd_energy_hartree"], 0.25)
        self.assertAlmostEqual(
            result["energies"]["std_sqd_energy_kcal_mol"],
            0.25 * HARTREE_TO_KCAL_MOL,
        )
        self.assertEqual(
            result["sqd_configuration"]["effective_samples_per_batch"], 2
        )


if __name__ == "__main__":
    unittest.main()
