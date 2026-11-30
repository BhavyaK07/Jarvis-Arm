"""Download the official SO-101 MuJoCo model (MJCF + meshes) for the simulator.

    python -m jarvis_arm.tools.fetch_so101_model            # -> third_party/so101_mjcf/
                                                            #  + third_party/xlerobot_finray/

Files come from TheRobotStudio/SO-ARM100 (Apache-2.0) at a PINNED commit, so
the sim never changes under you when upstream does. Bump SO_ARM100_SHA on
purpose, then re-run the sim tests.
"""
from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from pathlib import Path

SO_ARM100_SHA = "141aea7bcac2744d92998e30268c413202a56f96"   # main @ 2026-11-20
BASE = f"https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/{SO_ARM100_SHA}"
MODEL_FILE = "so101_new_calib_camera.xml"   # new calibration (zero = mid-range) + 32x32 wrist cam mount
DEFAULT_DEST = Path("third_party/so101_mjcf")


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "jarvis-arm-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def fetch(dest: Path = DEFAULT_DEST, force: bool = False) -> Path:
    dest = Path(dest)
    (dest / "assets").mkdir(parents=True, exist_ok=True)
    xml_path = dest / MODEL_FILE
    xml = _get(f"{BASE}/Simulation/SO101/{MODEL_FILE}").decode()
    xml_path.write_text(xml)
    meshes = sorted(set(re.findall(r'<mesh\s+file="([^"]+)"', xml)))
    for i, m in enumerate(meshes, 1):
        if "/" in m or ".." in m:
            raise ValueError(f"unexpected mesh path {m!r}")
        out = dest / "assets" / m
        if out.exists() and not force:
            continue
        print(f"  [{i}/{len(meshes)}] {m}")
        out.write_bytes(_get(f"{BASE}/Simulation/SO101/assets/{m}"))
    (dest / "LICENSE").write_bytes(_get(f"{BASE}/LICENSE"))
    (dest / "SOURCE.txt").write_text(
        f"TheRobotStudio/SO-ARM100 @ {SO_ARM100_SHA}\nSimulation/SO101/{MODEL_FILE} + assets/\n"
        "Licensed Apache-2.0 (see LICENSE). Not modified; jarvis_arm adds a camera,\n"
        "table and objects at load time (jarvis_arm/drivers/sim.py).\n")
    print(f"SO-101 model ready: {xml_path} ({len(meshes)} meshes)")
    return xml_path


# XLeRobot's SO-101 Fin-Ray set (Apache-2.0): one print plate holding the shortened
# fixed-jaw base, the moving-jaw base and a TPU fin. We only need the two bases as
# VISUAL meshes for gripper.fingers = finray (the fins are simulated as a linkage,
# drivers/finray.py). Each base is moved from the print plate onto the stock jaw
# mesh's frame with a transform found by ICP against the stock part (2026-11-29;
# ~50-60% of the surface lands within 0.5 mm, the rest is the cut-off finger).
XLE_SHA = "de51ed34cfe29ba1ca6d910a8e656fff6fd949ae"   # main @ 2026-11-16
XLE_URL = f"https://raw.githubusercontent.com/Vector-Wangel/XLeRobot/{XLE_SHA}/hardware/SO101_soft_fin.stl"
FINRAY_DEST = Path("third_party/xlerobot_finray")
# (output mesh, rank by triangle count on the plate, rotation rows, translation mm)
FINRAY_PARTS = (
    ("xle_fixed_jaw_base.stl", 0, ((0, 0, 1), (-1, 0, 0), (0, -1, 0)), (-35.284, 79.337, 200.821)),
    ("xle_moving_jaw_base.stl", 1, ((0, -1, 0), (-1, 0, 0), (0, 0, -1)), (127.290, 64.720, 23.961)),
)


def _read_stl(data: bytes):
    import numpy as np
    n = int.from_bytes(data[80:84], "little")
    rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                        count=n, offset=84)
    return rec["v"].astype(float)


def _write_stl(path: Path, tris) -> None:
    import numpy as np
    rec = np.zeros(len(tris), dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["v"] = tris
    path.write_bytes(b"jarvis_arm xlerobot finray".ljust(80, b" ") + len(tris).to_bytes(4, "little") + rec.tobytes())


def _bodies(tris):
    """Split a triangle soup into connected bodies (shared vertices), largest first."""
    import numpy as np
    keys = np.round(tris.reshape(-1, 3), 3)
    _, vid = np.unique(keys, axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    parent = list(range(vid.max() + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b, c in vid:
        ra = find(a)
        parent[find(b)] = ra
        parent[find(c)] = ra
    roots = np.array([find(a) for a in vid[:, 0]])
    groups = [tris[roots == r] for r in np.unique(roots)]
    return sorted(groups, key=len, reverse=True)


def fetch_finray(dest: Path = FINRAY_DEST, force: bool = False) -> None:
    import numpy as np
    dest = Path(dest)
    if not force and all((dest / f).exists() for f, *_ in FINRAY_PARTS):
        return
    dest.mkdir(parents=True, exist_ok=True)
    bodies = _bodies(_read_stl(_get(XLE_URL)))
    for name, rank, rot, t in FINRAY_PARTS:
        R, t = np.array(rot, float), np.array(t, float)
        _write_stl(dest / name, (bodies[rank] @ R.T + t) / 1000.0)    # mm -> m, stock mesh frame
    (dest / "SOURCE.txt").write_text(
        f"Vector-Wangel/XLeRobot @ {XLE_SHA}\nhardware/SO101_soft_fin.stl (Apache-2.0), split into its\n"
        "bodies, moved onto the stock SO-101 jaw mesh frames, scaled to metres. Visual only.\n")
    print(f"Fin-Ray jaw bases ready: {dest}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=str(DEFAULT_DEST))
    ap.add_argument("--force", action="store_true", help="re-download meshes that already exist")
    a = ap.parse_args(argv)
    fetch(Path(a.dest), a.force)
    fetch_finray(force=a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
