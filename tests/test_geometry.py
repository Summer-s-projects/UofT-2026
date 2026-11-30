import math
import unittest

from h2s_imucj_benchmark.geometry import MOLECULES, load_geometry


class MolecularGeometryTests(unittest.TestCase):
    def test_geometry_has_expected_atoms_and_bond_lengths(self):
        geometry = load_geometry("H2S")
        self.assertEqual([atom for atom, _ in geometry], ["S", "H", "H"])

        sulfur = geometry[0][1]
        for _, hydrogen in geometry[1:]:
            distance = math.dist(sulfur, hydrogen)
            self.assertAlmostEqual(distance, 1.3276, places=3)

    def test_hydrogen_geometry_is_available_for_quick_benchmark(self):
        geometry = load_geometry("H2")
        self.assertEqual([atom for atom, _ in geometry], ["H", "H"])
        self.assertAlmostEqual(math.dist(geometry[0][1], geometry[1][1]), 0.7414)

    def test_every_registered_molecule_has_a_parseable_geometry(self):
        expected_atom_counts = {"H2": 2, "LiH": 2, "BeH2": 3, "H2O": 3, "H2S": 3}
        self.assertEqual(set(MOLECULES), set(expected_atom_counts))
        for molecule, expected_count in expected_atom_counts.items():
            with self.subTest(molecule=molecule):
                self.assertEqual(len(load_geometry(molecule)), expected_count)


if __name__ == "__main__":
    unittest.main()
