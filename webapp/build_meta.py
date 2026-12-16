#!/usr/bin/env python3
"""Prepare lightweight metadata JSONs and databases.json for SCOPe40 + CATH S40 (and future AFDB50).

Zero bloat: points directly at existing sw_fast_0p_mmap DBs (~152 MB SCOPe40 + ~374 MB CATH S40)
or copies them into a self-contained staging folder for Docker builds.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

CATH_CLASSES = {
    "1": "Mainly Alpha",
    "2": "Mainly Beta",
    "3": "Alpha Beta",
    "4": "Few Secondary Structures",
    "6": "Special",
}


def build_cath_meta(all_ids_path: Path, cath_list_paths: list[Path], out_json: Path) -> int:
    ids = [ln.strip() for ln in all_ids_path.read_text().splitlines() if ln.strip()]
    id_set = set(ids)
    info: dict[str, tuple[str, int]] = {}
    for lp in cath_list_paths:
        if not lp.exists():
            continue
        with open(lp, "r", errors="replace") as fh:
            for ln in fh:
                if not ln or ln.startswith("#"):
                    continue
                parts = ln.split()
                if len(parts) < 11:
                    continue
                dom = parts[0]
                if dom in id_set and dom not in info:
                    cath_code = f"{parts[1]}.{parts[2]}.{parts[3]}.{parts[4]}"
                    length = int(parts[10])
                    info[dom] = (cath_code, length)
    rows = []
    for dom in ids:
        cath_code, length = info.get(dom, ("", 0))
        c_num = cath_code.split(".")[0] if cath_code else ""
        rows.append(
            dict(
                sid=dom,
                L=length,
                sccs=cath_code,
                pdb=dom[:4].lower(),
                region=f"chain {dom[4]}" if len(dom) > 4 else "",
                cl=CATH_CLASSES.get(c_num, ""),
                fold=".".join(cath_code.split(".")[:3]) if cath_code else "",
                superfamily=cath_code,
                family="",
                protein=f"CATH {cath_code}" if cath_code else dom,
                species="",
            )
        )
    out_json.write_text(json.dumps(rows, separators=(",", ":")))
    return len(rows)


def copy_db_files(src_prefix: Path, dst_prefix: Path):
    dst_prefix.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".meta", ".feat_u8", ".rscale_f32", ".aa"):
        src = Path(f"{src_prefix}{ext}")
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copy2(src, Path(f"{dst_prefix}{ext}"))
    t0 = Path(f"{src_prefix}.tier0_fp16")
    if t0.exists():
        shutil.copy2(t0, Path(f"{dst_prefix}.tier0_fp16"))
    ca_d16 = Path(f"{src_prefix}.ca_d16")
    ca_raw = Path(f"{src_prefix}.ca")
    if ca_d16.exists():
        shutil.copy2(ca_d16, Path(f"{dst_prefix}.ca_d16"))
    elif ca_raw.exists():
        shutil.copy2(ca_raw, Path(f"{dst_prefix}.ca"))
    else:
        raise FileNotFoundError(ca_raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dbs-dir", type=Path, required=True, help="Directory containing scope_target_0p.* and/or cath_target_0p.*")
    ap.add_argument("--scope-meta", type=Path, default=None, help="Optional SCOPe40 gallery_meta.json")
    ap.add_argument("--scope-zip", type=Path, default=None, help="Optional SCOPe40 structures.zip")
    ap.add_argument("--cath-list-latest", type=Path, default=None, help="Optional CATH domain list (v4.4/v4.3)")
    ap.add_argument("--cath-list-42", type=Path, default=None, help="Optional CATH v4.2 domain list fallback")
    ap.add_argument("--out-dir", type=Path, default=Path("webapp/data_local"))
    ap.add_argument("--copy-dbs", action="store_true", help="Copy mmap DB files into out-dir (for self-contained Docker builds)")
    ap.add_argument("--include-scope-zip", action="store_true", help="Include SCOPe structures.zip (otherwise fetched on demand / CA fallback)")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = []

    if Path(f"{args.dbs_dir / 'scope_target_0p'}.meta").exists():
        scope_prefix = args.out_dir / "scope_target_0p" if args.copy_dbs else args.dbs_dir / "scope_target_0p"
        if args.copy_dbs:
            copy_db_files(args.dbs_dir / "scope_target_0p", scope_prefix)
        scope_spec = dict(
            id="scope40",
            label="SCOPe40 (11.2k)",
            kind="scope",
            default=True,
            description="SCOPe 2.01 40% sequence-identity domains (11,202 domains)",
            prefix=str(scope_prefix),
            sva_table="scope_aa14",
            default_topk=1000,
        )
        if args.scope_meta and args.scope_meta.exists():
            scope_meta_out = args.out_dir / "scope40_meta.json"
            raw_scope = json.loads(args.scope_meta.read_text())
            slim_scope = [{k: v for k, v in m.items() if k != "seq"} for m in raw_scope]
            scope_meta_out.write_text(json.dumps(slim_scope, separators=(",", ":")))
            scope_spec["meta_json"] = str(scope_meta_out)
        if args.scope_zip and args.scope_zip.exists():
            if args.copy_dbs and args.include_scope_zip:
                dst_zip = args.out_dir / "scope40_structures.zip"
                shutil.copy2(args.scope_zip, dst_zip)
                scope_spec["structures_zip"] = str(dst_zip)
            elif not args.copy_dbs:
                scope_spec["structures_zip"] = str(args.scope_zip)
        cfg.append(scope_spec)

    if Path(f"{args.dbs_dir / 'cath_target_0p'}.meta").exists():
        cath_prefix = args.out_dir / "cath_target_0p" if args.copy_dbs else args.dbs_dir / "cath_target_0p"
        if args.copy_dbs:
            copy_db_files(args.dbs_dir / "cath_target_0p", cath_prefix)
        cath_spec = dict(
            id="cath_s40",
            label="CATH S40 (30.7k)",
            kind="cath",
            default=(not cfg),
            description="CATH S40 non-redundant domains (30,744 domains)",
            prefix=str(cath_prefix),
            sva_table="cath_aa14",
            default_topk=1000,
        )
        all_ids = args.dbs_dir / "all_ids_cath.txt"
        cath_lists = [p for p in (args.cath_list_latest, args.cath_list_42) if p is not None]
        if all_ids.exists() and cath_lists:
            cath_meta_out = args.out_dir / "cath_s40_meta.json"
            n_cath = build_cath_meta(all_ids, cath_lists, cath_meta_out)
            cath_spec["meta_json"] = str(cath_meta_out)
            cath_spec["description"] = f"CATH S40 non-redundant domains ({n_cath:,} domains)"
        cfg.append(cath_spec)

    cfg_path = args.out_dir / "databases.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"Wrote {cfg_path} with {len(cfg)} database(s): {[d['id'] for d in cfg]}")


if __name__ == "__main__":
    main()
