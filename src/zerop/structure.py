"""Backbone parsing for 0p.

* Read the first model and map polymeric selenomethionine (MSE) to methionine,
  including MSE recorded as HETATM. Skip all other HETATM residues.
* Keep residues with a CA, using NaN coordinates for missing N/C atoms.
  For HETATM MSE in mmCIF, use polymer metadata or, if unavailable, require
  backbone atoms N, CA and C.
* Start a segment at every chain change and wherever consecutive CA-CA
  distance is outside the open interval (2.5, 4.5) Angstrom.
* Select atoms by highest occupancy, preferring the first on ties. Report the
  selected CA's B-factor and its summed alternate occupancy, capped at 1.

mmCIF uses gemmi when installed and otherwise reads the relevant text categories.
"""
from __future__ import annotations

import gzip
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .constants import B62_ORDER

THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
_MODIFIED_TO_ONE = {"MSE": "M"}
_BB = ("N", "CA", "C")
_CIF_SUFFIXES = (".cif.gz", ".mmcif.gz", ".cif", ".mmcif")
_PDB_SUFFIXES = (".pdb.gz", ".ent.gz", ".pdb", ".ent")
STRUCT_SUFFIXES = _PDB_SUFFIXES + _CIF_SUFFIXES


def is_gzip_path(path) -> bool:
    return Path(path).name.lower().endswith(".gz")


def is_cif_path(path) -> bool:
    return Path(path).name.lower().endswith(_CIF_SUFFIXES)


def structure_stem(path) -> str:
    """Strip one recognized structure suffix (case-insensitive), preserving inner dots."""
    name = Path(path).name
    low = name.lower()
    for suf in STRUCT_SUFFIXES:
        if low.endswith(suf):
            return name[: -len(suf)]
    return Path(name).stem


@dataclass
class Backbone:
    """One structure (or one chain) ready for featurization."""
    name: str
    bb: np.ndarray            # (L, 3, 3) float32, atoms N, CA, C
    seq: str                  # one letter per residue; non-standard -> 'A'
    seg: np.ndarray           # (L,) int32 segment ids
    chains: list = field(default_factory=list)   # chain id per residue
    bfactor: np.ndarray | None = None           # (L,) float32 C-alpha B-factor when parsed
    occ: np.ndarray | None = None               # (L,) float32 C-alpha occupancy when parsed

    def __len__(self):
        return len(self.bb)

    @property
    def ca(self):
        return self.bb[:, 1]

    def select_chain(self, chain: str) -> "Backbone":
        m = np.array([c == chain for c in self.chains], bool)
        if not m.any():
            raise ValueError(f"chain {chain!r} not found in {self.name}")
        return Backbone(f"{self.name}_{chain}", self.bb[m], "".join(np.array(list(self.seq))[m]),
                        self.seg[m], [chain] * int(m.sum()),
                        None if self.bfactor is None else self.bfactor[m],
                        None if self.occ is None else self.occ[m])


def _open_text(path: Path):
    if is_gzip_path(path):
        return gzip.open(path, "rt", errors="replace")
    return open(path, errors="replace")


_CIF_TOKEN = re.compile(r"""'(.*?)'(?=\s|$)|"(.*?)"(?=\s|$)|([^\s#]\S*)|#[^\n]*""")


def _cif_tokens(fh):
    """Yield CIF 1.1 values with a flag distinguishing bare syntax from quoted text."""
    for line in fh:
        if line.startswith(";"):
            lines = [line[1:]]
            for line in fh:
                if line.startswith(";"):
                    break
                lines.append(line)
            else:
                raise ValueError("unterminated mmCIF text field")
            yield "".join(lines).rstrip("\n"), False
            continue
        for match in _CIF_TOKEN.finditer(line):
            single, double, bare = match.groups()
            if bare is not None:
                yield bare, True
            elif single is not None or double is not None:
                yield single if single is not None else double, False


def _cif_syntax(token):
    if token is None or not token[1]:
        return ""
    value = token[0].lower()
    if value.startswith(("_", "data_", "save_")) or value in ("loop_", "stop_", "global_"):
        return value
    return ""


def _cif_value(token):
    value, bare = token
    return None if bare and value in (".", "?") else value


def _cif_float(value, default):
    if value is not None:
        try:
            return float(value.split("(", 1)[0])  # CIF numbers can carry a standard uncertainty.
        except ValueError:
            pass
    return default


def _cif_text_categories(fh, names):
    categories = {name: {} for name in names}

    def column(tag):
        category, _, key = tag.partition(".")
        if category in categories:
            return categories[category].setdefault(key, [])
        return None

    tokens = iter(_cif_tokens(fh))
    token = next(tokens, None)
    if _cif_syntax(token).startswith("data_"):
        token = next(tokens, None)
    while token is not None:
        syntax = _cif_syntax(token)
        if syntax.startswith("data_"):
            break
        if syntax == "loop_":
            columns = []
            token = next(tokens, None)
            while _cif_syntax(token).startswith("_"):
                columns.append(column(_cif_syntax(token)))
                token = next(tokens, None)
            if not columns:
                raise ValueError("mmCIF loop has no columns")
            index = 0
            while token is not None and not _cif_syntax(token):
                values = columns[index]
                if values is not None:
                    values.append(_cif_value(token))
                index = (index + 1) % len(columns)
                token = next(tokens, None)
            if index:
                raise ValueError("incomplete mmCIF loop row")
            continue
        if syntax.startswith("_"):
            values = column(syntax)
            token = next(tokens, None)
            if token is None or _cif_syntax(token):
                raise ValueError(f"missing value for mmCIF tag {syntax}")
            if values is not None:
                values.append(_cif_value(token))
        token = next(tokens, None)
    return categories


def _cif_categories(path: Path, *names):
    try:
        import gemmi
    except ImportError:
        with _open_text(path) as fh:
            return _cif_text_categories(fh, names)

    block = gemmi.cif.read(str(path))[0]
    return {
        name: {key.lower(): [None if value is False else value for value in values]
               for key, values in block.get_mmcif_category(f"{name}.").items()}
        for name in names
    }


# Filenames written by structure predictors whose PDB output carries no prediction header:
# AlphaFold DB (AF-<acc>-F1-model_v4), ColabFold (<job>_unrelaxed_rank_001_alphafold2_ptm_...),
# and ESMFold. Experimental metadata in the file still takes precedence.
_PREDICTED_STEM = re.compile(r"^AF-|_(?:un)?relaxed_rank_\d+|alphafold|colabfold|esmfold", re.IGNORECASE)


def bfactor_source(path) -> str:
    """Classify a file's B-factor field from its structure metadata."""
    path = Path(path)
    predicted = _PREDICTED_STEM.search(structure_stem(path)) is not None
    if is_cif_path(path):
        qa_categories = ("_ma_qa_metric", "_ma_qa_metric_global", "_ma_qa_metric_local")
        cats = _cif_categories(path, "_exptl", "_struct", "_software", *qa_categories)
        methods = (value.upper() for value in cats["_exptl"].get("method", []) if value)
        for method in methods:
            if "THEORETICAL" not in method and "ALPHAFOLD" not in method:
                return "experimental"
            predicted |= "ALPHAFOLD" in method
        predicted |= any(any(cats[category].values()) for category in qa_categories)
        predicted |= any(value and "ALPHAFOLD" in value.upper()
                         for category, key in (("_struct", "title"), ("_software", "name"))
                         for value in cats[category].get(key, []))
    else:
        with _open_text(path) as fh:
            for line in fh:
                rec = line[:6].strip()
                if rec in ("ATOM", "HETATM", "MODEL"):
                    break
                header = line.upper()
                if re.match(r"REMARK\s+2\s+RESOLUTION\b", header):
                    return "experimental"
                if rec == "EXPDTA" and any(method in header for method in (
                    "DIFFRACTION", "MICROSCOPY", "NMR", "SCATTERING", "ELECTRON CRYSTALLOGRAPHY",
                    "INFRARED", "FLUORESCENCE TRANSFER", "EPR",
                )):
                    return "experimental"
                if rec in ("HEADER", "TITLE", "EXPDTA", "REMARK") and "ALPHAFOLD" in header:
                    predicted = True
    return "predicted" if predicted else "unknown"


def _save_atom(atoms, ca_occs, atom, altloc, xyz, occ, biso):
    if atom == "CA":
        ca_occs[altloc] = max(ca_occs.get(altloc, 0.0), occ)
    if atom not in atoms or occ > atoms[atom][1]:
        atoms[atom] = (xyz, occ, biso)


def _residues_from_pdb(path: Path):
    """Yield selected atoms and C-alpha occupancy in file order for model 0."""
    residues: dict = {}
    seen_model = False
    with _open_text(path) as fh:
        for line in fh:
            rec = line[:6].strip()
            if rec == "MODEL":
                if seen_model:
                    break
                seen_model = True
                continue
            if rec == "ENDMDL":
                break
            resname = line[17:20].strip()
            if rec != "ATOM" and not (rec == "HETATM" and resname in _MODIFIED_TO_ONE):
                continue
            atom = line[12:16].strip()
            if atom not in _BB:
                continue
            ch = line[21]
            key = (ch, line[22:26], line[26], rec)
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            try:
                occ = float(line[54:60])
            except ValueError:
                occ = 1.0
            try:
                biso = float(line[60:66])
            except ValueError:
                biso = np.nan
            if key not in residues:
                residues[key] = (resname, {}, {})
            _, atoms, ca_occs = residues[key]
            _save_atom(atoms, ca_occs, atom, line[16], xyz, occ, biso)
    for (ch, *_), (resname, atoms, ca_occs) in residues.items():
        yield (ch,), resname, atoms, min(1.0, sum(ca_occs.values()))


def _residues_from_cif(path: Path):
    cats = _cif_categories(path, "_atom_site", "_entity", "_entity_poly", "_struct_asym")
    site, entity, entity_poly, asym = (cats[name] for name in (
        "_atom_site", "_entity", "_entity_poly", "_struct_asym",
    ))
    entity_types = dict(zip(entity.get("id", []), entity.get("type", [])))
    polymer_entities = set(entity_poly.get("entity_id", [])) - {None}
    asym_entities = dict(zip(asym.get("id", []), asym.get("entity_id", [])))
    models = site.get("pdbx_pdb_model_num")
    first_model = models[0] if models else None
    residues: dict = {}

    for values in zip(*site.values()):
        row = dict(zip(site, values))
        if row.get("pdbx_pdb_model_num") != first_model:
            break
        atom = row.get("auth_atom_id") or row.get("label_atom_id")
        if atom not in _BB:
            continue
        resname = row.get("auth_comp_id") or row.get("label_comp_id")
        is_het = row.get("group_pdb") == "HETATM"
        if is_het and resname not in _MODIFIED_TO_ONE:
            continue
        asym_id = row.get("label_asym_id")
        ch = row.get("auth_asym_id") or asym_id or ""
        entity_id = row.get("label_entity_id") or asym_entities.get(asym_id)
        label_seq = row.get("label_seq_id")
        require_backbone = False
        if is_het:
            entity_type = entity_types.get(entity_id)
            if entity_type:
                if entity_type.lower() != "polymer":
                    continue
            elif entity_id and polymer_entities:
                if entity_id not in polymer_entities:
                    continue
            else:
                require_backbone = label_seq is None
        chain_key = (ch, asym_id, entity_id)
        seq_id = row.get("auth_seq_id") or label_seq
        key = (chain_key, seq_id, row.get("pdbx_pdb_ins_code"), resname, is_het)
        xyz = tuple(_cif_float(row.get(k), None) for k in ("cartn_x", "cartn_y", "cartn_z"))
        if None in xyz:
            continue
        occ = _cif_float(row.get("occupancy"), 1.0)
        biso = _cif_float(row.get("b_iso_or_equiv"), 20.0)
        if key not in residues:
            residues[key] = (require_backbone, {}, {})
        _, atoms, ca_occs = residues[key]
        _save_atom(atoms, ca_occs, atom, row.get("label_alt_id"), xyz, occ, biso)

    for (chain_key, _, _, resname, _), (require_backbone, atoms, ca_occs) in residues.items():
        if not require_backbone or all(atom in atoms for atom in _BB):
            yield chain_key, resname, atoms, min(1.0, sum(ca_occs.values()))


def read_structure(path, name: str | None = None) -> Backbone:
    """Parse a PDB (``.pdb``/``.ent``, optionally ``.gz``) or mmCIF file into a :class:`Backbone`."""
    path = Path(path)
    if name is None:
        name = structure_stem(path)
    gen = _residues_from_cif(path) if is_cif_path(path) else _residues_from_pdb(path)

    bb, seq, seg, chains, bfactors, occs = [], [], [], [], [], []
    s = 0
    last_chain, last_ca = None, None
    _NAN3 = (np.nan, np.nan, np.nan)
    for chain_key, resname, atoms, ca_occ in gen:
        if "CA" not in atoms:
            continue
        x = np.array([atoms[a][0] if a in atoms else _NAN3 for a in _BB], dtype=np.float64)
        if chain_key != last_chain:
            s += 1
            last_chain, last_ca = chain_key, None
        if last_ca is not None and not (2.5 < float(np.linalg.norm(x[1] - last_ca)) < 4.5):
            s += 1
        last_ca = x[1]
        bb.append(x)
        aa = THREE_TO_ONE.get(resname) or _MODIFIED_TO_ONE.get(resname, "X")
        seq.append(aa if aa in B62_ORDER else "A")
        seg.append(s)
        chains.append(chain_key[0])
        bfactors.append(atoms["CA"][2])
        occs.append(ca_occ)
    if not bb:
        raise ValueError(f"no residues with CA in {path}")
    bf = np.asarray(bfactors, dtype=np.float32)
    oc = np.asarray(occs, dtype=np.float32)
    return Backbone(name, np.asarray(bb, dtype=np.float32), "".join(seq),
                    np.asarray(seg, dtype=np.int32), chains,
                    None if not np.isfinite(bf).any() else bf, oc)


def list_chains(bbone: Backbone):
    """Chain ids in file order."""
    out = []
    for c in bbone.chains:
        if c not in out:
            out.append(c)
    return out
