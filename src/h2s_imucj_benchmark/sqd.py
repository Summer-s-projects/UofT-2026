import math
import time

import numpy as np
from qiskit_addon_sqd.configuration_recovery import recover_configurations
from qiskit_addon_sqd.counts import counts_to_arrays
from qiskit_addon_sqd.fermion import solve_fermion
from qiskit_addon_sqd.subsampling import (
    postselect_by_hamming_right_and_left,
    subsample,
)

from .chemistry import MolecularProblem
from .config import BenchmarkConfig


HARTREE_TO_KCAL_MOL = 627.509474


def run_sqd(
    counts: dict[str, int],
    problem: MolecularProblem,
    config: BenchmarkConfig,
) -> dict:
    if sum(counts.values()) != config.shots:
        raise ValueError(
            f"Expected {config.shots} measurement shots, received {sum(counts.values())}"
        )

    start = time.perf_counter()
    bitstring_matrix, probabilities = counts_to_arrays(counts=counts)
    max_configs = math.comb(problem.num_orbitals, problem.num_electrons[0])
    effective_samples_per_batch = config.effective_samples_per_batch(
        problem.num_orbitals, problem.num_electrons[0]
    )
    hamming_right = np.sum(
        bitstring_matrix[:, problem.num_orbitals :], axis=1
    )
    hamming_left = np.sum(bitstring_matrix[:, : problem.num_orbitals], axis=1)
    valid_mask = (
        (hamming_right == problem.num_electrons[0])
        & (hamming_left == problem.num_electrons[1])
    )
    valid_particle_fraction = float(np.sum(probabilities[valid_mask]))
    valid_matrix, valid_probabilities = postselect_by_hamming_right_and_left(
        bitstring_matrix=bitstring_matrix,
        probabilities=probabilities,
        hamming_right=problem.num_electrons[0],
        hamming_left=problem.num_electrons[1],
    )
    if len(valid_matrix) == 0:
        raise ValueError("No raw measurement bitstrings preserve both particle counts")

    top_k = min(effective_samples_per_batch, len(valid_matrix))
    top_indices = np.argsort(valid_probabilities)[::-1][:top_k]
    raw_energy, _, _, _ = solve_fermion(
        valid_matrix[top_indices],
        problem.one_body,
        problem.two_body,
        open_shell=False,
        spin_sq=0,
    )

    rng = np.random.default_rng(config.sqd_seed)
    avg_occupancies = None
    energy_history = []
    spin_history = []

    for iteration in range(config.iterations):
        if avg_occupancies is None:
            current_matrix = bitstring_matrix
            current_probabilities = probabilities
        else:
            current_matrix, current_probabilities = recover_configurations(
                bitstring_matrix=bitstring_matrix,
                probabilities=probabilities,
                avg_occupancies=avg_occupancies,
                num_elec_a=problem.num_electrons[0],
                num_elec_b=problem.num_electrons[1],
                rand_seed=rng,
            )

        postselected_matrix, postselected_probabilities = (
            postselect_by_hamming_right_and_left(
                bitstring_matrix=current_matrix,
                probabilities=current_probabilities,
                hamming_right=problem.num_electrons[0],
                hamming_left=problem.num_electrons[1],
            )
        )
        if len(postselected_matrix) == 0:
            raise ValueError(
                f"SQD iteration {iteration + 1} has no configurations in the target particle sector"
            )
        batches = subsample(
            bitstring_matrix=postselected_matrix,
            probabilities=postselected_probabilities,
            samples_per_batch=effective_samples_per_batch,
            num_batches=config.batches,
            rand_seed=rng,
        )

        batch_energies = []
        batch_spins = []
        batch_occupancies = []
        for batch in batches:
            if len(batch) == 0:
                raise ValueError(
                    f"SQD iteration {iteration + 1} produced an empty configuration batch"
                )
            energy, _, occupancies, spin = solve_fermion(
                batch,
                problem.one_body,
                problem.two_body,
                open_shell=False,
                spin_sq=0,
            )
            batch_energies.append(float(energy))
            batch_spins.append(float(spin))
            batch_occupancies.append(occupancies)

        avg_occupancies = tuple(np.mean(batch_occupancies, axis=0))
        energy_history.append(batch_energies)
        spin_history.append(batch_spins)

    sqd_seconds = time.perf_counter() - start
    final_energies = np.asarray(energy_history[-1], dtype=float)
    mean_electronic_energy = float(np.mean(final_energies))
    min_electronic_energy = float(np.min(final_energies))
    std_electronic_energy = float(np.std(final_energies))
    sqd_energy = mean_electronic_energy + problem.core_energy
    min_sqd_energy = min_electronic_energy + problem.core_energy
    raw_postselected_energy = float(raw_energy) + problem.core_energy
    error_hartree = abs(sqd_energy - problem.casci_energy)
    raw_error_hartree = abs(raw_postselected_energy - problem.casci_energy)

    return {
        "energies": {
            "sqd_energy_hartree": float(sqd_energy),
            "mean_sqd_energy_hartree": float(sqd_energy),
            "min_sqd_energy_hartree": float(min_sqd_energy),
            "std_sqd_energy_hartree": std_electronic_energy,
            "std_sqd_energy_kcal_mol": float(
                std_electronic_energy * HARTREE_TO_KCAL_MOL
            ),
            "casci_energy_hartree": float(problem.casci_energy),
            "absolute_error_hartree": float(error_hartree),
            "absolute_error_kcal_mol": float(error_hartree * HARTREE_TO_KCAL_MOL),
        },
        "sample_quality": {
            "valid_particle_fraction": valid_particle_fraction,
            "valid_particle_shots": int(
                round(valid_particle_fraction * sum(counts.values()))
            ),
            "unique_bitstrings": int(len(bitstring_matrix)),
            "valid_unique_bitstrings": int(len(valid_matrix)),
            "raw_postselected_configuration_count": int(top_k),
            "raw_postselected_energy_hartree": float(raw_postselected_energy),
            "raw_postselected_error_kcal_mol": float(
                raw_error_hartree * HARTREE_TO_KCAL_MOL
            ),
        },
        "sqd_configuration": {
            "configured_samples_per_batch": int(config.samples_per_batch),
            "effective_samples_per_batch": int(effective_samples_per_batch),
            "single_spin_configuration_space": max_configs,
        },
        "sqd_iterations": energy_history,
        "spin_squared_by_iteration": spin_history,
        "sqd_postprocessing_seconds": sqd_seconds,
    }
