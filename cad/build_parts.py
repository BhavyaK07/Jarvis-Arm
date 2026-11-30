"""Custom printed parts for the Jarvis SO-101 build (12 V STS3215 servos).

Run:  cad/.venv/bin/python cad/build_parts.py          (writes cad/out/*.stl + *.step)

Units are mm. Values marked VERIFY need a caliper check before the final print.

The stock SO-101 parts are NOT made here: print them straight from
https://github.com/TheRobotStudio/SO-ARM100/tree/main/STL/SO101/Individual

Parts:
  coupon  - servo-pocket fit test. Three pockets at 0.20 / 0.35 / 0.50 mm clearance
            (1 / 2 / 3 notches on the edge). Push a servo in; the snuggest pocket that
            still lets it slide in by hand is the clearance for our custom parts.
  tray    - Pi 4 + Waveshare bus adapter plate. NOT ready to print: the adapter's hole
            pattern is a guess, and this plate will probably become the floor of the
            pedestal. Measure your adapter first.

Removed (2026-11-28): the Pi Camera Module 3 + ToF bracket. We switched to a 32x32 USB
wrist camera, and it will be merged with the wrist roll + Fin-Ray gripper into one part.
"""
from pathlib import Path
import urllib.request

import cadquery as cq

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
VENDOR = HERE / "vendor"

# ---- servo, measured from the SO-ARM100 repo's STS3215 STEP ----
SERVO_STEP = VENDOR / "STS3215_03a.step"
SERVO_STEP_URL = ("https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/main/"
                  "STEP/SO100/STS3215_03a.step")
SERVO_X = 45.4        # length incl. ear flanges (STEP: x -22.7..22.7)
SERVO_Y = 24.8        # width (STEP: y -12.4..12.4)
BODY_FLOOR_Z = -16.0  # bottom of the main case in the STEP frame. Below it only the rear
                      # plate, the connector pins and a raised pad hang down, all within
                      # y = +-10 mm, so they drop through the coupon's window.


def servo_model():
    """The real servo shape, downloaded once into cad/vendor/."""
    if not SERVO_STEP.exists():
        VENDOR.mkdir(exist_ok=True)
        print(f"downloading {SERVO_STEP_URL}")
        urllib.request.urlretrieve(SERVO_STEP_URL, SERVO_STEP)
    return cq.importers.importStep(str(SERVO_STEP))


# ---------------- fit-test coupon ----------------
def coupon(clearances=(0.20, 0.35, 0.50), depth=12.0, wall=2.4, floor=2.0):
    n = len(clearances)
    pitch = SERVO_Y + 2 * max(clearances) + wall
    L = SERVO_X + 2 * max(clearances) + 2 * wall
    W = pitch * n + wall
    H = floor + depth
    blk = cq.Workplane("XY").box(L, W, H, centered=(True, True, False))
    y0 = -W / 2 + wall + (SERVO_Y + 2 * max(clearances)) / 2
    for i, c in enumerate(clearances):
        cy = y0 + i * pitch
        pocket = (cq.Workplane("XY").workplane(offset=floor)
                  .center(0, cy).rect(SERVO_X + 2 * c, SERVO_Y + 2 * c).extrude(depth + 1))
        blk = blk.cut(pocket)
        # through-window: the underside features hang through; a 2 mm ledge along each
        # long wall carries the flat case bottom
        win = (cq.Workplane("XY").center(0, cy)
               .rect(SERVO_X + 2 * c, SERVO_Y + 2 * c - 4.0).extrude(floor + 0.1))
        blk = blk.cut(win)
        # identification: i+1 notches on the +x edge
        for k in range(i + 1):
            g = (cq.Workplane("XY").workplane(offset=H - 1.2)
                 .center(L / 2 - 1.2, cy - 3 + 3 * k).rect(2.4, 1.6).extrude(1.3))
            blk = blk.cut(g)
    return blk, y0, pitch, floor, clearances


def check_coupon(c, y0, pitch, floor, clearances):
    """Seat the real servo in each pocket and report any overlap (should be 0)."""
    servo = servo_model()
    for i, cc in enumerate(clearances):
        placed = servo.translate((0, y0 + i * pitch, floor - BODY_FLOOR_Z))
        inter = c.intersect(placed)
        v = inter.val().Volume() if inter.vals() else 0.0
        print(f"  pocket {i + 1} ({cc:.2f} mm): overlap with the real servo {v:.2f} mm^3")


# ---------------- electronics tray (not final) ----------------
PI_HOLES = (58.0, 49.0)      # Raspberry Pi 4 mounting pattern
PI_SIZE = (85.0, 56.0)
WS_HOLES = (37.0, 28.0)      # Waveshare Bus Servo Adapter (A) pattern - VERIFY
WS_SIZE = (42.0, 33.0)       # VERIFY


def tray(standoff_h=5.0, plate_t=3.0):
    gap, margin = 10.0, 8.0
    L = margin + WS_SIZE[0] + gap + PI_SIZE[0] + margin
    W = PI_SIZE[1] + 2 * margin
    pl = cq.Workplane("XY").box(L, W, plate_t, centered=False)

    def standoffs(wp, pts, od, hd):
        wp = wp.union(cq.Workplane("XY").workplane(offset=plate_t).pushPoints(pts)
                      .circle(od / 2).extrude(standoff_h))
        return wp.cut(cq.Workplane("XY").workplane(offset=plate_t + 0.5).pushPoints(pts)
                      .circle(hd / 2).extrude(standoff_h))

    # adapter on the left (jack end facing -x), Pi on the right
    ws0 = (margin, (W - WS_SIZE[1]) / 2)
    ox, oy = ws0[0] + (WS_SIZE[0] - WS_HOLES[0]) / 2, ws0[1] + (WS_SIZE[1] - WS_HOLES[1]) / 2
    pts_ws = [(ox + dx, oy + dy) for dx in (0, WS_HOLES[0]) for dy in (0, WS_HOLES[1])]
    # Pi pattern sits 3.5 mm in from the board corner
    px, py = margin + WS_SIZE[0] + gap + 3.5, margin + 3.5
    pts_pi = [(px + dx, py + dy) for dx in (0, PI_HOLES[0]) for dy in (0, PI_HOLES[1])]
    pl = standoffs(pl, pts_pi, 6.0, 2.2)     # M2.5 self-tapping
    pl = standoffs(pl, pts_ws, 5.5, 2.2)
    # M3 corner holes + zip-tie slots between the boards
    corners = [(4, 4), (L - 4, 4), (4, W - 4), (L - 4, W - 4)]
    pl = pl.cut(cq.Workplane("XY").pushPoints(corners).circle(1.7).extrude(plate_t))
    x = margin + WS_SIZE[0] + gap / 2
    for y in (W * 0.25, W * 0.75):
        pl = pl.cut(cq.Workplane("XY").center(x, y).rect(2.0, 8.0).extrude(plate_t))
    return pl, pts_pi, pts_ws, (L, W)


def export(shape, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("stl", "step"):
        cq.exporters.export(shape, str(OUT / f"{name}.{ext}"))
    bb = shape.val().BoundingBox()
    print(f"{name}: {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm -> {OUT / name}.stl")


if __name__ == "__main__":
    c, y0, pitch, floor, cl = coupon()
    export(c, "servo_pocket_fit_coupon")
    check_coupon(c, y0, pitch, floor, cl)
    t, pp, pw, _ = tray()
    export(t, "electronics_tray")
    print("  (tray is a draft: verify the Waveshare holes before printing)")
