"""Fixed constants of the 0p method.

None of these were fitted to any protein dataset (see README, "What zero-parameter means").
"""

#: Per-residue descriptor width (10 linear + 45 quadratic partner terms).
DIM = 55

#: Stage-1 domain-vector width.
TIER0_DIM = 512

#: Seed of the fixed random projections used by the 512D domain vector.
TIER0_SEED = 77

#: Smith-Waterman substitution score: COS_SCALE * cos(x_i, y_j) + COS_SHIFT.
COS_SCALE = 55.0
COS_SHIFT = -20.0

#: Affine gaps (open, extend), in the same units as the substitution score.
GAP_OPEN = 21.0
GAP_EXTEND = 2.1

#: Cross-domain similarity local scaling (hubness correction). Always 0 in 0p.
CSLS = 0.0

#: BLOSUM62 weight added to the substitution score in the primary search config.
AA_WEIGHT = 1.4

#: Amino-acid order shared by the C++ kernels (BLOSUM62 row/column order).
B62_ORDER = "ARNDCQEGHILKMFPSTWYV"

#: Flags of the primary ca_reflect search configuration.
#: score = (fwd - rev) * sqrt(TM_ms * lrLDDT). --rescore3d is pure MIT and works in every
#: build; the paper-v1 score (Foldseek TM-align * all-pair LDDT) is --rescore3d-legacy and
#: needs a -DZEROP_WITH_TMALIGN=ON build.
PRIMARY_SEARCH_FLAGS = (
    "--cos-scale", str(COS_SCALE), "--cos-shift", str(COS_SHIFT),
    "--gap-open", str(GAP_OPEN), "--gap-extend", str(GAP_EXTEND),
    "--csls", str(CSLS), "--aa-weight", str(AA_WEIGHT),
    "--rev", "--comp-bias", "--rescore3d",
)

#: Same as PRIMARY_SEARCH_FLAGS but without the 3D rescoring stage (score = fwd - rev).
#: Used automatically when a (pre-MIT-rescore3d) kernel lacks 3D rescoring.
SEQ_ONLY_SEARCH_FLAGS = tuple(f for f in PRIMARY_SEARCH_FLAGS if f != "--rescore3d")

#: Paper-v1 legacy 3D rescoring flags (Foldseek TM-align + all-pair LDDT; GPL TM-align build only).
LEGACY_SEARCH_FLAGS = tuple("--rescore3d-legacy" if f == "--rescore3d" else f for f in PRIMARY_SEARCH_FLAGS)
