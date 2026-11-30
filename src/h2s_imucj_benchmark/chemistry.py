from dataclasses import dataclass
from functools import reduce
from pathlib import Path

import ffsim
import numpy as np
import scipy.linalg
from pyscf import ao2mo, cc, gto, mcscf, mp, scf
from qiskit import QuantumCircuit, QuantumRegister

from .config import BenchmarkConfig
from .geometry import get_molecule_spec, load_geometry


@dataclass
class MolecularProblem:
    molecule_key: str
    formula: str
    geometry_file: str
    molecule: object
    mean_field: object
    geometry: list[tuple[str, tuple[float, float, float]]]
    natural_orbitals: np.ndarray
    natural_occupations: np.ndarray
    num_orbitals: int
    num_electrons: tuple[int, int]
    one_body: np.ndarray
    two_body: np.ndarray
    core_energy: float
    casci_energy: float
    interaction_pairs: tuple
    circuit: QuantumCircuit | None


def compute_natural_orbitals(mean_field) -> tuple[np.ndarray, np.ndarray]:
    mp2 = mp.MP2(mean_field).run()
    density_ao = mp2.make_rdm1(ao_repr=True)
    overlap = mean_field.get_ovlp()
    density_metric = reduce(np.dot, (overlap, density_ao, overlap))
    occupations, orbitals = scipy.linalg.eigh(density_metric, overlap)
    return np.flip(orbitals, axis=1), np.flip(occupations)


def _common_local_interaction_pairs(
    num_orbitals: int,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    same_spin_pairs = [(i, i + 1) for i in range(num_orbitals - 1)]
    opposite_spin_pairs = [
        (i, i) for i in range(num_orbitals) if i % 4 == 0
    ]
    return same_spin_pairs, opposite_spin_pairs


def build_molecular_problem(
    config: BenchmarkConfig, include_circuit: bool = True
) -> MolecularProblem:
    spec = get_molecule_spec(config.molecule)
    geometry = load_geometry(spec.key)
    molecule = gto.M(
        atom=geometry,
        unit="Angstrom",
        spin=spec.spin,
        charge=spec.charge,
        basis=config.basis,
        verbose=0,
    )

    mean_field = scf.RHF(molecule)
    mean_field.kernel()
    if not mean_field.converged:
        raise RuntimeError(f"Restricted Hartree-Fock did not converge for {spec.key}")

    natural_orbitals, natural_occupations = compute_natural_orbitals(mean_field)

    num_orbitals = mean_field.mo_coeff.shape[1]
    num_electrons = molecule.nelec
    interaction_pairs = ()
    circuit = None
    if include_circuit:
        ccsd = cc.CCSD(mean_field, mo_coeff=natural_orbitals).run()
        t1 = ccsd.t1
        t2 = ccsd.t2
        interaction_pairs = _common_local_interaction_pairs(num_orbitals)

        real_ucj = ffsim.UCJOpSpinBalanced.from_t_amplitudes(
            t1=t1,
            t2=t2,
            n_reps=1,
            interaction_pairs=interaction_pairs,
            optimize=True,
            options={"maxiter": 1000},
        )

        nocc, nvir = t1.shape
        orbital_generator = np.zeros((nocc + nvir, nocc + nvir), dtype=complex)
        orbital_generator[:nocc, nocc:] = t1
        orbital_generator[nocc:, :nocc] = t1.T
        imaginary_rotation = scipy.linalg.expm(1j * orbital_generator)
        n_reps = real_ucj.orbital_rotations.shape[0]
        orbital_rotations = np.repeat(
            imaginary_rotation[np.newaxis, :, :], n_reps, axis=0
        )

        imucj = ffsim.UCJOpSpinBalanced(
            diag_coulomb_mats=real_ucj.diag_coulomb_mats,
            orbital_rotations=orbital_rotations,
        )

        qubits = QuantumRegister(2 * num_orbitals, "q")
        circuit = QuantumCircuit(qubits)
        hartree_fock = ffsim.qiskit.PrepareHartreeFockJW(
            num_orbitals, num_electrons
        )
        circuit.append(hartree_fock, qubits)
        imucj_operation = ffsim.qiskit.UCJOpSpinBalancedJW(ucj_op=imucj)
        imucj_operation.label = "Im-uCJ"
        circuit.append(imucj_operation, qubits)
        circuit.measure_active()

    casci = mcscf.CASCI(mean_field, num_orbitals, num_electrons)
    one_body, core_energy = casci.get_h1cas(natural_orbitals)
    two_body = ao2mo.restore(
        1,
        casci.get_h2cas(natural_orbitals),
        num_orbitals,
    )
    casci_energy = casci.kernel(natural_orbitals)[0]

    return MolecularProblem(
        molecule_key=spec.key,
        formula=spec.formula,
        geometry_file=spec.geometry_file,
        molecule=molecule,
        mean_field=mean_field,
        geometry=geometry,
        natural_orbitals=natural_orbitals,
        natural_occupations=natural_occupations,
        num_orbitals=num_orbitals,
        num_electrons=num_electrons,
        one_body=one_body,
        two_body=two_body,
        core_energy=float(core_energy),
        casci_energy=float(casci_energy),
        interaction_pairs=interaction_pairs,
        circuit=circuit,
    )


def geometry_source(config: BenchmarkConfig) -> str:
    return get_molecule_spec(config.molecule).source
