"""Contract-4 validator: one run_manifest.json.

Usage: python validators/validate_c4.py RUN_MANIFEST_JSON [--data-root DIR]
Output files are resolved against DATA_ROOT (VG_DATA_ROOT). Exit 0 = pass, 1 = fail.
Inputs are never modified."""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from foundation import common as cm                    # noqa: E402
from foundation.c4_checks import check_manifest        # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("manifest")
    ap.add_argument("--data-root", default=os.environ.get("VG_DATA_ROOT"))
    a = ap.parse_args(argv)
    if not a.data_root:
        print("ERROR [C4.data_root] --data-root not given and VG_DATA_ROOT is not set\nRESULT: FAIL (1 errors, 0 warnings)")
        return 1
    try:
        m = cm.load_json(a.manifest)
    except (OSError, ValueError) as ex:
        print(f"ERROR [C4.json] cannot read {a.manifest}: {ex}\nRESULT: FAIL (1 errors, 0 warnings)")
        return 1
    return check_manifest(m, a.data_root, a.manifest).finish()


if __name__ == "__main__":
    sys.exit(main())
