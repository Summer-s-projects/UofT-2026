import math
from dataclasses import asdict, dataclass

from .geometry import MOLECULES


@dataclass(frozen=True)
class BenchmarkConfig:
    molecule: str = "H2"
    basis: str = "sto-3g"
    shots: int = 10
    simulator_seed: int = 2026
    sqd_seed: int = 24
    iterations: int = 5
    batches: int = 5
    samples_per_batch: int = 100

    def __post_init__(self) -> None:
        if self.molecule not in MOLECULES:
            supported = ", ".join(MOLECULES)
            raise ValueError(f"Unsupported molecule {self.molecule!r}. Choose one of: {supported}")
        if self.shots < 1:
            raise ValueError("shots must be a positive integer")
        if self.iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if self.batches < 1:
            raise ValueError("batches must be a positive integer")
        if self.samples_per_batch < 1:
            raise ValueError("samples_per_batch must be a positive integer")

    def effective_samples_per_batch(
        self, num_orbitals: int, num_electrons_alpha: int
    ) -> int:
        if num_orbitals < 1:
            raise ValueError("num_orbitals must be positive")
        if not 0 <= num_electrons_alpha <= num_orbitals:
            raise ValueError("num_electrons_alpha must be between 0 and num_orbitals")

        max_configs = math.comb(num_orbitals, num_electrons_alpha)
        subspace_cap = min(max_configs, max(2, max_configs // 4))
        return min(self.samples_per_batch, subspace_cap)

    def to_dict(self) -> dict:
        return asdict(self)
