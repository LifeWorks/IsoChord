"""zerop: zero-parameter protein structure search (0p).

Quick start::

    from zerop import read_structure, featurize, domain_vector
    b = read_structure("1abc.pdb")
    X = featurize(b.bb, b.seg)        # (L, 55) per-residue descriptor
    v = domain_vector(X, b.seg)       # (512,) Stage-1 vector
"""
__version__ = "2.0.0"

from .calibrate import Stage2CRCLookup  # noqa: F401
from .constants import (AA_WEIGHT, COS_SCALE, COS_SHIFT, CSLS, DIM, GAP_EXTEND, GAP_OPEN,  # noqa: F401
                        TIER0_DIM)
from .features import featurize, polymer_null_moments  # noqa: F401
from .lolalign import LolAlignHit, LolAlignNotFound, lolalign_hits  # noqa: F401
from .pool import domain_vector  # noqa: F401
from .structure import Backbone, read_structure  # noqa: F401
