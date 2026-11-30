from dataclasses import dataclass


@dataclass(frozen=True)
class BackendSpec:
    key: str
    display_name: str
    connectivity: str


BACKENDS = (
    BackendSpec("fake_fez", "Fake FEZ", "heavy-hex"),
    BackendSpec("fake_nighthawk", "Fake Nighthawk", "square"),
)


def create_fake_backend(backend_key: str):
    if backend_key == "fake_fez":
        from qiskit_ibm_runtime.fake_provider import FakeFez

        return FakeFez()
    if backend_key == "fake_nighthawk":
        from qiskit_ibm_runtime.fake_provider import FakeNighthawk

        return FakeNighthawk()
    raise ValueError(f"Unsupported backend: {backend_key}")
