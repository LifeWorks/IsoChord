#!/usr/bin/env python3
"""Write the SCOPe40 / CATH S40 labels used by the refit to one npz (env: ZEROP_PANEL_ROOT).

usage: export_labels.py <out.npz>. Point ZEROP_SVA_LABELS at the file to run sva_common (fit,
evaluation, CQR refit) on a node without the paper panel code.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.environ["ZEROP_PANEL_ROOT"], "scripts"))
import panel_common as P  # noqa: E402

out = {}
for bench in ("scope_q1000", "scope_all", "cath"):
    es = P.make_evalset(bench)
    out[f"{bench}__ids"] = np.asarray(es.ids, dtype=str)
    out[f"{bench}__labels"] = np.asarray([[str(v) for v in es.labels[i]] for i in range(es.N)], dtype=str)
    out[f"{bench}__queries"] = np.asarray(es.queries, dtype=str)
    out[f"{bench}__alignable"] = np.asarray([bool(es.alignable[i]) for i in range(es.N)])
    print(bench, es.N, len(es.queries))
np.savez_compressed(sys.argv[1], **out)
