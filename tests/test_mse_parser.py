"""Regression tests for selenomethionine in PDB and mmCIF backbones."""

import gzip
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from zerop.features import featurize
from zerop.structure import bfactor_source, read_structure


@pytest.fixture(params=["pdb", "gemmi", "text"])
def structure_format(request, monkeypatch):
    if request.param == "gemmi":
        pytest.importorskip("gemmi")
    elif request.param == "text":
        monkeypatch.setitem(sys.modules, "gemmi", None)
    return request.param


def _residue(seq, resname, x, *, group="ATOM", atoms=("N", "CA", "C"),
             alt=".", occ=1.0, b=20.0, y=0.0, asym="A", entity="1", chain="A", model=1):
    offsets = {"N": -1.2, "CA": 0.0, "C": 1.2}
    return [dict(group=group, atom=atom, alt=alt, resname=resname, asym=asym, entity=entity,
                 seq=seq, x=x + offsets.get(atom, 0.0), y=y, occ=occ, b=b, chain=chain, model=model)
            for atom in atoms]


def _write_pdb(path, rows):
    lines = ["EXPDTA    X-RAY DIFFRACTION\n"]
    current_model = None
    for serial, row in enumerate(rows, 1):
        if row["model"] != current_model:
            if current_model is not None:
                lines.append("ENDMDL\n")
            current_model = row["model"]
            lines.append(f"MODEL     {current_model:4d}\n")
        alt = " " if row["alt"] == "." else row["alt"]
        lines.append(
            f"{row['group']:6}{serial:5d} {row['atom']:^4}{alt}{row['resname']:>3} "
            f"{row['chain']}{row['seq']:4d}    {row['x']:8.3f}{row['y']:8.3f}{0:8.3f}"
            f"{row['occ']:6.2f}{row['b']:6.2f}\n"
        )
    path.write_text("".join(lines) + "ENDMDL\nEND\n")


def _write_cif(path, rows, metadata):
    lines = ["data_test", "_struct.title", ";Synthetic structure", "with MSE", ";",
             "_exptl.method 'X-RAY DIFFRACTION'", "#"]
    if metadata:
        lines.extend(["loop_", "_entity.id", "_entity.type", "1 polymer",
                      "2 non-polymer", "#", "_entity_poly.entity_id 1",
                      "loop_", "_struct_asym.id", "_struct_asym.entity_id", "A 1", "L 2", "#"])
    fields = ("group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_entity_id "
              "label_seq_id Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv auth_seq_id auth_asym_id "
              "pdbx_PDB_model_num")
    lines.append("loop_")
    lines.extend(f"_atom_site.{field}" for field in fields.split())
    for serial, row in enumerate(rows, 1):
        label_seq = row["seq"] if metadata and row["entity"] == "1" else "."
        lines.append(
            "{group} {serial} {element} '{atom}' {alt} {resname} {asym} {entity} {label_seq} "
            "{x:.3f} {y:.3f} 0.000 {occ:.2f} {b:.2f} {seq} {chain} {model}"
            .format(serial=serial, element=row["atom"][0], label_seq=label_seq, **row)
        )
    contents = "\n".join(lines) + "\n#\n"
    if path.suffix == ".gz":
        with gzip.open(path, "wt") as fh:
            fh.write(contents)
    else:
        path.write_text(contents)


def _write_structure(tmp_path, structure_format, rows, *, metadata=True, compressed=False):
    if structure_format == "pdb":
        path = tmp_path / "sample.pdb"
        _write_pdb(path, rows)
    else:
        path = tmp_path / ("sample.cif.gz" if compressed else "sample.cif")
        _write_cif(path, rows, metadata)
    return path


@pytest.mark.parametrize("occupancies", [(0.5, 0.5), (0.55, 0.6)])
def test_mse_retains_backbone_and_altlocs(tmp_path, structure_format, occupancies):
    occ_a, occ_b = occupancies
    rows = (_residue(1, "ALA", 0.0)
            + _residue(2, "MSE", 3.8, group="HETATM", alt="A", occ=occ_a, b=34.0)
            + _residue(2, "MSE", 3.8, group="HETATM", alt="B", occ=occ_b, b=51.0, y=0.4)
            + _residue(3, "GLY", 7.6)
            + _residue(1, "TRP", 20.0, model=2))
    path = _write_structure(tmp_path, structure_format, rows)
    bb = read_structure(path)
    assert bb.seq == "AMG"
    assert bb.chains == ["A", "A", "A"]
    assert len(set(bb.seg)) == 1
    np.testing.assert_array_equal(bb.occ, [1, 1, 1])
    y, b = (0.0, 34.0) if occ_a == occ_b else (0.4, 51.0)
    np.testing.assert_array_equal(bb.bfactor, [20, b, 20])
    np.testing.assert_allclose(bb.bb[1], [[2.6, y, 0], [3.8, y, 0], [5.0, y, 0]])
    assert bfactor_source(path) == "experimental"


def test_mse_featurizes_across_neighbors(tmp_path, structure_format):
    # Add flanks so MSE has another internal residue available as a feature partner.
    rows = (_residue(1, "SER", -3.8) + _residue(2, "ALA", 0.0)
            + _residue(3, "MSE", 3.8, group="HETATM", alt="A", occ=0.5)
            + _residue(3, "MSE", 3.8, group="HETATM", alt="B", occ=0.5, y=0.4)
            + _residue(4, "GLY", 7.6) + _residue(5, "THR", 11.4))
    path = _write_structure(tmp_path, structure_format, rows, compressed=True)
    bb = read_structure(path)
    assert bb.seq == "SAMGT"
    assert len(set(bb.seg)) == 1
    features = featurize(bb.bb, bb.seg)
    assert features.shape == (5, 55)
    assert np.isfinite(features).all()
    np.testing.assert_allclose(np.linalg.norm(features[1:4], axis=1), 1.0)


def test_skips_other_hetatm_and_mse_without_ca(tmp_path, structure_format):
    rows = (_residue(1, "ALA", 0.0, atoms=("CA",))
            + _residue(2, "HOH", 20.0, group="HETATM", atoms=("O",))
            + _residue(3, "ATP", 24.0, group="HETATM", atoms=("C",))
            + _residue(4, "MG", 28.0, group="HETATM", atoms=("MG",))
            + _residue(7, "SEP", 36.0, group="HETATM")
            + _residue(5, "MSE", 32.0, group="HETATM", atoms=("N", "C"))
            + _residue(6, "GLY", 3.8, atoms=("CA",)))
    bb = read_structure(_write_structure(tmp_path, structure_format, rows))
    assert bb.seq == "AG"
    assert len(set(bb.seg)) == 1
    assert np.isnan(bb.bb[:, (0, 2)]).all()


@pytest.mark.parametrize("structure_format", ["gemmi", "text"], indirect=True)
def test_cif_distinguishes_polymeric_and_free_mse(tmp_path, structure_format):
    rows = (_residue(1, "ALA", 0.0)
            + _residue(2, "MSE", 3.8, group="HETATM", atoms=("CA",))
            + _residue(3, "GLY", 7.6)
            + _residue(4, "MSE", 11.4, group="HETATM", asym="L", entity="?"))
    bb = read_structure(_write_structure(tmp_path, structure_format, rows))
    assert bb.seq == "AMG"
    assert len(set(bb.seg)) == 1
    assert np.isnan(bb.bb[1, (0, 2)]).all()


@pytest.mark.parametrize("structure_format", ["gemmi", "text"], indirect=True)
def test_cif_without_entity_metadata(tmp_path, structure_format):
    rows = (_residue(1, "ALA", 0.0, entity=".")
            + _residue(2, "MSE", 3.8, group="HETATM", entity=".")
            + _residue(3, "GLY", 7.6, entity=".")
            + _residue(4, "MSE", 11.4, group="HETATM", atoms=("CA",), entity=".")
            + _residue(5, "MSE", 20.0, group="HETATM", entity=".")
            + _residue(1, "MSE", 23.8, group="HETATM", asym="B", entity="."))
    bb = read_structure(_write_structure(tmp_path, structure_format, rows, metadata=False))
    assert bb.seq == "AMGMM"
    assert bb.chains == ["A"] * 5
    np.testing.assert_array_equal(bb.seg, [1, 1, 1, 2, 3])


@pytest.mark.parametrize("fmt", ["pdb", "gemmi"])
def test_viewer_renumbers_polymeric_mse_as_met(tmp_path, fmt):
    if fmt == "gemmi":
        pytest.importorskip("gemmi")
    from webapp.engine import _extract_chain_pdb_from_text

    rows = (_residue(1, "ALA", 0.0)
            + _residue(3, "MSE", 3.8, group="HETATM", alt="B", occ=0.8)
            + _residue(4, "MSE", 6.0, group="HETATM", atoms=("N", "C"))
            + _residue(5, "GLY", 7.6))
    if fmt == "gemmi":
        rows += _residue(6, "MSE", 25.0, group="HETATM", asym="L", entity="2")
    path = _write_structure(tmp_path, fmt, rows)
    rendered = _extract_chain_pdb_from_text(path.read_text(), path.name, "A")
    ca_records = [line for line in rendered.splitlines() if line[12:16].strip() == "CA"]
    assert [(line[17:20], int(line[22:26])) for line in ca_records] == [
        ("ALA", 1), ("MET", 2), ("GLY", 3),
    ]


_SCOPE_PDB = os.environ.get("ZEROP_SCOPE_PDB")
_MSE_CA = re.compile(rb"^HETATM.{6} CA .MSE ", re.MULTILINE)


@pytest.mark.skipif(not _SCOPE_PDB or not Path(_SCOPE_PDB).is_dir(),
                    reason="ZEROP_SCOPE_PDB does not point to a SCOPe PDB directory")
def test_real_scope_mse_matches_atom_met(tmp_path):
    for path in Path(_SCOPE_PDB).glob("*.pdb"):
        contents = path.read_bytes().split(b"ENDMDL", 1)[0]
        if _MSE_CA.search(contents):
            break
    else:
        pytest.skip("local SCOPe PDB directory has no first-model HETATM MSE with CA")

    control = tmp_path / "met.pdb"
    control.write_bytes(re.sub(rb"^HETATM(.{11})MSE ", rb"ATOM  \1MET ", contents, flags=re.MULTILINE))
    actual, expected = read_structure(path), read_structure(control)
    assert actual.seq == expected.seq and "M" in actual.seq
    np.testing.assert_array_equal(actual.bb, expected.bb)
    np.testing.assert_array_equal(actual.seg, expected.seg)
    np.testing.assert_array_equal(actual.occ, expected.occ)
    np.testing.assert_array_equal(actual.bfactor, expected.bfactor)
