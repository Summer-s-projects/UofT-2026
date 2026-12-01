# Molecular SQD Benchmark

This repository runs one selected molecule through RHF, MP2 natural orbitals, a single-layer Im-uCJ circuit, local fake-backend simulation, and sample-based quantum diagonalization (SQD). It compares Fake FEZ (heavy-hex connectivity) with Fake Nighthawk (square connectivity).

The RHF-to-MP2 explanation below is a concise English summary of the relevant molecular-chemistry section of the author's Spanish thesis, [*Inicialización amortizada del algoritmo VQE mediante modelos predictivos aplicados a Hamiltonianos moleculares*](data/TT1-2027-A030.pdf). The diagrams and post-MP2 workflow describe **this repository's code**, not the thesis VQE pipeline.

> **Scope:** this project does not run a VQE loop that iteratively measures energy and updates ansatz parameters, and it does not submit jobs to an IBM QPU. It uses a CCSD-derived Im-uCJ circuit, samples it with Aer configured from fake backend snapshots, and post-processes the counts with SQD.

## From molecular geometry to MP2 natural orbitals

The selected XYZ geometry, charge, spin, and STO-3G basis define a finite-basis electronic-structure problem. With fixed nuclei (Born–Oppenheimer approximation), its electronic Hamiltonian in atomic units is

```math
\hat H_e = -\frac{1}{2}\sum_i \nabla_i^2 - \sum_{iA}\frac{Z_A}{r_{iA}} + \sum_{i \lt j}\frac{1}{r_{ij}}, \qquad \hat H_{\mathrm{total}} = \hat H_e + E_{\mathrm{NN}}
```

Here the terms represent electron kinetic energy, electron–nuclear attraction, electron–electron repulsion, and the constant nuclear-repulsion energy. The thesis provides the background for this preparation stage; the implementation is in [`chemistry.py`](src/h2s_imucj_benchmark/chemistry.py).

### RHF: input, self-consistent loop, output

PySCF's restricted Hartree–Fock calculation takes the molecule and basis and solves for a closed-shell mean-field state [9]. It begins with a trial density, builds a Fock matrix, solves the generalized eigenvalue problem, refills the lowest spatial orbitals in pairs, and updates the density. It repeats until the SCF calculation converges:

$$
F[D]C = SC\varepsilon,
\qquad
D_{\mu\nu}=2\sum_{i\in\mathrm{occ}} C_{\mu i}C_{\nu i}^{*}.
$$

The converged output is the RHF energy, canonical molecular-orbital coefficients $C$, orbital energies $\varepsilon$, occupations, and density. RHF is the mean-field reference; by itself, it does not describe the instantaneous electron correlation [1, 2].

### MP2: correlated density to natural orbitals

The code passes the converged RHF solution to MP2. MP2 adds a second-order perturbative treatment of electron correlation. For this workflow, the important output is the MP2 one-particle reduced density matrix in the AO basis, requested with `make_rdm1(ao_repr=True)`. The program then solves a generalized eigenvalue problem using that density and the AO overlap matrix $S$:

$$
S D_{\mathrm{AO}}^{\mathrm{MP2}} S C_{\mathrm{NO}}
= S C_{\mathrm{NO}} n.
$$

The columns of $C_{\mathrm{NO}}$ are natural-orbital coefficients; the eigenvalues $n$ are the orbital occupations. The code sorts them from largest to smallest. Unlike canonical orbitals, ordered by Fock orbital energy, natural orbitals are ordered by occupation in the correlated MP2 density. See `compute_natural_orbitals()` in [`chemistry.py`](src/h2s_imucj_benchmark/chemistry.py).

The thesis discusses natural orbitals as a way to identify a compact active space. **This repository does not remove any orbitals:** it retains every spatial orbital in the selected STO-3G basis. Natural orbitals change the basis used for the subsequent calculations; here they do not reduce the qubit count.

```mermaid
%%{init: {"themeVariables": {"fontSize": "10px"}, "flowchart": {"padding": 25, "nodeSpacing": 40, "rankSpacing": 45}}}%%
flowchart TD
    A["Selected XYZ geometry,<br/>charge, spin"] --> B["PySCF molecule and<br/>STO-3G AO basis"]
    B --> C["AO overlap and<br/>electronic integrals"]
    C --> D["RHF: trial density"]
    D --> E["Build Fock matrix and solve<br/>the generalized eigenproblem"]
    E --> F["Occupy orbitals in pairs<br/>and update density"]
    F --> G{"RHF SCF<br/>converged?"}
    G -->|"No: iterate"| E
    G -->|"Yes"| H["Converged RHF orbitals<br/>and density"]
    H --> I["MP2"]
    I --> J["MP2 1-RDM<br/>in AO basis"]
    J --> K["Generalized eigensolve<br/>with overlap S"]
    K --> L["Natural orbitals<br/>and occupations"]
    classDef rhfMp2 fill:#e8f5e9,stroke:#2e7d32,color:#1b5e20,stroke-width:2px
    class D,E,F,G,H,I,J,K,L rhfMp2
```

**Green — RHF/MP2 preparation:** marks the SCF cycle through the natural-orbital output.

## From orbitals to the second-quantized Hamiltonian

The one- and two-electron integrals are transformed from the AO basis into the natural-orbital basis. For the one-electron matrix, this is

$$
h^{\mathrm{NO}} = C_{\mathrm{NO}}^\dagger h^{\mathrm{AO}} C_{\mathrm{NO}}
$$

with the analogous four-index transformation for the electron-repulsion integrals. The resulting finite-basis electronic Hamiltonian can be written in second quantization as

```math
\hat H = E_{\mathrm{NN}} + \sum_{pq,\sigma} h_{pq} a_{p\sigma}^{\dagger} a_{q\sigma} + \frac{1}{2}\sum_{pqrs,\sigma\tau}(pq \mid rs) a_{p\sigma}^{\dagger} a_{r\tau}^{\dagger} a_{s\tau} a_{q\sigma}.
```

The creation and annihilation operators act on spin-orbital occupations in Fock space. In code, the natural-orbital integrals are supplied to CASCI and to the SQD fermionic solver. CASCI provides the reference energy used to report the SQD error. The current CASCI call uses **all** spatial orbitals and **all** molecular electrons; it is full-space CASCI within the chosen basis, not an orbital-truncated active-space calculation [2, 3, 4].

## Where uCJ comes from, and which variant this repository uses

A unitary cluster-Jastrow (uCJ) ansatz combines number-conserving one-body orbital rotations, generated by $\hat K$, with a Jastrow correlation operator, $\hat J$, built from products of number operators. The orbital rotations dress the diagonal Jastrow correlation factors. Here, “u” means **unitary**. The coefficient constraints make the exponentials unitary. A $k$-fold form is [5, 6, 7]:

$$
|\Psi_{\mathrm{uCJ}}\rangle =
\prod_{\ell=1}^{k} e^{-\hat K_\ell}e^{\hat J_\ell}e^{\hat K_\ell}
|\Phi_{\mathrm{HF}}\rangle,
$$

$$
\hat K = \sum_{pq,\sigma} K_{pq,\sigma}a^\dagger_{p\sigma}a_{q\sigma},
\qquad
\hat J = \sum_{pq,\sigma\tau} J_{pq,\sigma\tau}
\hat n_{p\sigma}\hat n_{q\tau}.
$$

This repository uses the **Im-uCJ** variant introduced in [7], with one repetition and CCSD amplitudes supplied through `ffsim`. Im-uCJ is treated here as the selected ansatz variant; this README does not derive its variant-specific operator or claim a custom derivation. The concrete implementation is in [`chemistry.py`](src/h2s_imucj_benchmark/chemistry.py).

## The workflow this repository actually executes

After constructing the molecular problem, the code prepares a Hartree–Fock occupation state, applies the Im-uCJ circuit, and measures. The circuit gates use Jordan–Wigner encoding. It transpiles that logical circuit separately for Fake FEZ and Fake Nighthawk, uses `AerSimulator.from_backend` for local sampling, and gives each backend's counts to SQD. SQD post-selects and samples configurations, iteratively recovers configurations, and solves the fermionic problem; the resulting energies are compared with the CASCI reference [8].

The logical Im-uCJ circuit uses one **shared local interaction-pair set** for both backends: nearest-neighbor same-spin pairs and heavy-hex-compatible opposite-spin diagonal pairs. This keeps the ansatz fixed while isolating the effect of backend connectivity and noise; the backend-specific transpiler then maps that same circuit to each device. The selected pairs are recorded in each result JSON.

```mermaid
%%{init: {"themeVariables": {"fontSize": "10px"}, "flowchart": {"padding":100, "nodeSpacing": 40, "rankSpacing": 45}}}%%
flowchart TD
    NO["Full MP2 natural-orbital basis"] --> CCSD["CCSD amplitudes"]
    CCSD --> IM["ffsim constructs one-repetition Im-uCJ"]
    HF["Hartree-Fock occupation state"] --> CIRCUIT["Logical circuit and measurement"]
    IM --> CIRCUIT
    NO --> INTEGRALS["Natural-orbital one- and two-electron integrals"]
    INTEGRALS --> CASCI["Full-space CASCI reference energy"]
    CIRCUIT --> FEZTRANS["Transpile to Fake FEZ"]
    CIRCUIT --> NIGHTTRANS["Transpile to Fake Nighthawk"]
    FEZ["Fake FEZ: heavy-hex"] --> FEZTRANS
    NIGHT["Fake Nighthawk: square"] --> NIGHTTRANS
    FEZTRANS --> FEZAER["Local Aer sampling"]
    NIGHTTRANS --> NIGHTAER["Local Aer sampling"]
    FEZAER --> FEZCOUNTS["Fake FEZ counts"]
    NIGHTAER --> NIGHTCOUNTS["Fake Nighthawk counts"]
    FEZCOUNTS --> SQD["SQD configuration recovery and fermionic solves"]
    NIGHTCOUNTS --> SQD
    INTEGRALS --> SQD
    SQD --> COMPARE["Compare SQD energies with CASCI"]
    CASCI --> COMPARE
    classDef quantumInputs fill:#e8eaf6,stroke:#3949ab,color:#1a237e,stroke-width:2px
    class HF,NO quantumInputs
    classDef finalComparison fill:#fff3e0,stroke:#ef6c00,color:#7f2704,stroke-width:3px
    class COMPARE finalComparison
```

**Blue — initialized quantum-workflow inputs:** the Hartree–Fock reference state and full MP2 natural-orbital basis. **Amber — final comparison:** SQD energies against the CASCI reference. Green in the preceding diagram identifies RHF/MP2 preprocessing.

No credentials or real QPU access are involved. `AerSimulator.from_backend` configures simulation from the fake backend's basis gates, coupling map, and device noise model; these are simulated results, not hardware measurements ([Qiskit Aer documentation](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html)).

## H₂S backend comparison (1,000 shots per backend)

The following results are from the archived run [`h2s-im-ucj-1000shots-20261130T172355.603700Z-0c0bebb4`](results/h2s-im-ucj-1000shots-20261130T172355.603700Z-0c0bebb4/). Both simulations use the same H₂S circuit and settings; the fake backend determines the transpiled circuit and Aer noise model.

| Metric | Fake FEZ (heavy-hex) | Fake Nighthawk (square) | What the comparison shows |
|---|---:|---:|---|
| Transpiled circuit depth | 337 | **193** | Nighthawk is about 43% shallower. |
| Two-qubit CZ gates | 504 | **281** | Nighthawk uses about 44% fewer CZ gates. |
| Total transpiled gates | 2,293 | **1,519** | Nighthawk has fewer gates overall. |
| Aer sampling time | 10,508.5 s (~2 h 55 min) | **833.5 s (~13 min 54 s)** | Nighthawk was about 12.6× faster in this run. |
| Shots in the 9α/9β particle sector | 131/1,000 (13.1%) | **420/1,000 (42.0%)** | Nighthawk produced more particle-sector-valid shots. |
| Distinct raw bitstrings (distinct valid configurations) | 637 (24) | **269 (25)** | Nighthawk had fewer distinct raw outcomes; the valid-configuration counts were similar. |
| Original saved SQD absolute error vs. CASCI | **0.089 kcal/mol** | 0.543 kcal/mol | The original saved analysis has the lower error for FEZ. |
| Recomputed SQD absolute error vs. CASCI, using the current mean-final-batch metric | 11.648 kcal/mol | **9.617 kcal/mol** | The recomputed analysis has the lower error for Nighthawk. |

The two SQD error rows use different saved analyses, so the apparent reversal is not evidence that one backend consistently gives the more accurate energy. The original values are retained in `original_sqd_analysis`; the recomputed values use this repository's current primary metric, the mean energy of the final SQD iteration's batches. The raw counts and circuits were not changed during recomputation. Under that current metric, Nighthawk's error is lower, but both errors are much larger than in the original analysis.

Some draft figures for this comparison (314/1,000 and 569/1,000 valid shots, and 270 Nighthawk bitstrings) do not match the archived result files. This table uses the archived counts: 131/1,000 and 420/1,000 valid shots, and 269 Nighthawk bitstrings.

## Molecules and geometries

The geometries below are stored in `data/` and were copied from the internship's molecular experiments. Coordinates are in ångströms; each calculation uses a neutral singlet and STO-3G.

| Selector | Molecule | Cartesian geometry |
|---|---|---|
| `H2` | H₂ | H (0, 0, 0); H (0, 0, 0.7414) |
| `LiH` | LiH | Li (0, 0, 0); H (0, 0, 1.5950) |
| `BeH2` | BeH₂ | Be (0, 0, 0); H (0, 0, ±1.3340) |
| `H2O` | H₂O | O (0, 0, 0); H (0, ±0.7570, −0.5870) |
| `H2S` | H₂S | S (0, 0, 0); H (0, ±0.9560, −0.9210) |

One run processes only the selected molecule on both fake backends.

## Install and run

GitHub Codespaces installs `requirements.txt` through [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json). In an existing Codespace, or in a local Python 3.12 environment, install the same dependencies with:

```bash
python -m pip install -r requirements.txt
```

Restart the notebook kernel after installation and select the environment where the dependencies were installed. Open [`notebooks/molecule_backend_comparison.ipynb`](notebooks/molecule_backend_comparison.ipynb), choose a molecule, set shots, and run all cells. The default is H₂ with 10 shots per backend, intended only as a quick smoke test.

Run the benchmark from a terminal:

```bash
python -m h2s_imucj_benchmark.runner --molecule H2 --shots 10
```

Use `--shots 1000` for a higher-shot run. Each invocation writes a new timestamped folder under `results/`, including a manifest, one JSON file per backend, circuit and layout images, and energy plots. Default reproducibility seeds are simulator seed `2026` and SQD seed `24`.

SQD caps the configured `samples_per_batch` at one quarter of the alpha-spin configuration space (with a minimum of two, bounded by the space size). It reports the mean final-iteration batch energy as the primary SQD energy, along with the minimum, batch standard deviation, raw particle-sector fraction, unique raw/valid bitstrings, and energy from the most-probable raw valid configurations.

Recompute SQD and regenerate the figures from a completed run's saved counts without running Aer:

```bash
python -m h2s_imucj_benchmark.runner \
  --recompute-sqd results/<run-directory>
```

This recalculates only the post-processing; it does not rebuild or resample the circuit. The original energy analysis is retained in each result JSON under `original_sqd_analysis`, and the manifest records that no Aer sampling occurred. In particular, reanalysis of an older run cannot change the ansatz that produced its saved counts; newly restricted interaction pairs apply only to new benchmark runs.

Run tests with:

```bash
python -m pytest
```

## References used in this repository

The thesis is used only as background for the geometry-to-RHF-to-MP2 explanation. The other references below support methods actually used by this repository; the thesis's unrelated VQE-optimizer and machine-learning bibliography is intentionally omitted.

1. **Project thesis (Spanish; RHF-to-MP2 background).** Cruz Trejo Said Carbot, *Inicialización amortizada del algoritmo VQE mediante modelos predictivos aplicados a Hamiltonianos moleculares*, Trabajo Terminal I, Escuela Superior de Cómputo, Instituto Politécnico Nacional, 2026. Local copy: [`data/TT1-2027-A030.pdf`](data/TT1-2027-A030.pdf).
2. P. W. Atkins and R. Friedman, *Molecular Quantum Mechanics*, 5th ed. Oxford University Press, 2011.
3. S. McArdle, S. Endo, A. Aspuru-Guzik, S. C. Benjamin, and X. Yuan, “Quantum computational chemistry,” *Reviews of Modern Physics*, vol. 92, no. 1, 015003, 2020. https://doi.org/10.1103/RevModPhys.92.015003
4. S. Pijeau and E. G. Hohenstein, “Improved Complete Active Space Configuration Interaction Energies with a Simple Correction from Density Functional Theory,” *Journal of Chemical Theory and Computation*, vol. 13, no. 3, pp. 1130–1146, 2017. https://doi.org/10.1021/acs.jctc.6b00893
5. Y. Matsuzawa and Y. Kurashige, “A Jastrow-type decomposition in quantum chemistry for low-depth quantum circuits,” *Journal of Chemical Theory and Computation*, vol. 16, no. 2, pp. 944–952, 2020. https://doi.org/10.1021/acs.jctc.9b00963
6. M. Motta, K. J. Sung, K. B. Whaley, M. Head-Gordon, and J. Shee, “Bridging physical intuition and hardware efficiency for correlated electronic states: the local unitary cluster Jastrow ansatz for electronic structure,” *Chemical Science*, vol. 14, no. 40, pp. 11213–11227, 2023. https://doi.org/10.1039/D3SC02516K
7. N. V. Tkachenko, H. Ren, W. M. Billings, R. Tomann, K. B. Whaley, and M. Head-Gordon, “Beyond real: Alternative unitary cluster Jastrow models for molecular electronic structure calculations on near-term quantum computers,” arXiv:2505.10963, 2025. https://doi.org/10.48550/arXiv.2505.10963
8. J. Robledo-Moreno et al., “Chemistry Beyond the Scale of Exact Diagonalization on a Quantum-Centric Supercomputer,” *Science Advances*, vol. 11, no. 25, eadu9991, 2025. https://doi.org/10.1126/sciadv.adu9991
9. Q. Sun, T. C. Berkelbach, N. S. Blunt, G. H. Booth, S. Guo, Z. Li, J. Liu, J. McClain, S. Sharma, S. Wouters, and G. K.-L. Chan, “PySCF: the Python-based simulations of chemistry framework,” *WIREs Computational Molecular Science*, vol. 8, e1340, 2018. https://doi.org/10.1002/wcms.1340

### Software documentation

- [ffsim documentation](https://qiskit.github.io/ffsim/)
- [Qiskit Addon SQD documentation](https://quantum.cloud.ibm.com/docs/en/addons/qiskit-addon-sqd)
- [Qiskit Aer `AerSimulator`](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html)
