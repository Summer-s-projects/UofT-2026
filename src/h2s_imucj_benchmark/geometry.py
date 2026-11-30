from pathlib import Path
from typing import NamedTuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class MoleculeSpec(NamedTuple):
    key: str
    formula: str
    geometry_file: str
    source: str
    charge: int = 0
    spin: int = 0


MOLECULES = {
    "H2": MoleculeSpec("H2", "H₂", "h2.xyz", "Original internship molecules notebook"),
    "LiH": MoleculeSpec("LiH", "LiH", "lih.xyz", "Original internship molecules notebook"),
    "BeH2": MoleculeSpec("BeH2", "BeH₂", "beh2.xyz", "Original internship molecules notebook"),
    "H2O": MoleculeSpec("H2O", "H₂O", "h2o.xyz", "Original internship molecules notebook"),
    "H2S": MoleculeSpec("H2S", "H₂S", "h2s_geometry.xyz", "Original internship molecules notebook"),
}


def get_molecule_spec(name: str) -> MoleculeSpec:
    normalized_name = name.strip().upper()
    for key, spec in MOLECULES.items():
        if key.upper() == normalized_name:
            return spec
    supported = ", ".join(MOLECULES)
    raise ValueError(f"Unsupported molecule {name!r}. Choose one of: {supported}")


def load_geometry(name: str) -> list[tuple[str, tuple[float, float, float]]]:
    spec = get_molecule_spec(name)
    path = PROJECT_ROOT / "data" / spec.geometry_file
    lines = path.read_text(encoding="utf-8").splitlines()
    atom_count = int(lines[0])
    atoms = []

    for line in lines[2:]:
        fields = line.split()
        if len(fields) != 4:
            raise ValueError(f"Expected an XYZ atom row, got: {line!r}")
        element, x, y, z = fields
        atoms.append((element, (float(x), float(y), float(z))))

    if len(atoms) != atom_count:
        raise ValueError(f"XYZ declares {atom_count} atoms but contains {len(atoms)}")
    return atoms
