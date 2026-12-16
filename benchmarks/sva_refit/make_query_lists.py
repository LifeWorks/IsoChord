#!/usr/bin/env python3
"""Held-out query lists for the SVA refit (env: ZEROP_PANEL_ROOT, ZEROP_SVA_REFIT_DIR).

* scope_heldout10203_queries.txt: SCOPe40 all-vs-all queries minus the 999 q1000 development queries.
* cath_unseen6146_queries.txt: CATH S40 domains whose topology is absent from the 263 topologies of
  the 1,000 development queries (6,146 domains, 1,126 topologies).
"""
import os
from pathlib import Path

import sva_common as C

out = Path(os.environ["ZEROP_SVA_REFIT_DIR"]) / "cands"
out.mkdir(parents=True, exist_ok=True)
q1 = set(C.evalset("scope_q1000").queries)
held = [q for q in C.evalset("scope_all").queries if q not in q1]
assert len(held) == 10203, len(held)
(out / "scope_heldout10203_queries.txt").write_text("\n".join(held) + "\n")
ec = C.evalset("cath")
dev_top = {ec.labels[ec.di[q]][2] for q in ec.queries}
unseen = [ec.ids[i] for i in range(ec.N) if ec.alignable[i] and ec.labels[i][2] not in dev_top]
assert len(unseen) == 6146 and len(dev_top) == 263, (len(unseen), len(dev_top))
(out / "cath_unseen6146_queries.txt").write_text("\n".join(unseen) + "\n")
print(len(held), len(unseen))
