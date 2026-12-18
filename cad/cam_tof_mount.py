"""Wrist camera + ToF mount for the XLeRobot Fin-Ray gripper.

Run:  cad/.venv/bin/python cad/cam_tof_mount.py     (-> cad/out/cam_tof_mount.stl/.step)

What it is: the official SO-101 "hex-nut" 32x32 wrist camera mount (TheRobotStudio
SO-ARM100, Apache-2.0), unchanged where it bolts on, plus a ToF arm grafted on:
a 2.5 mm leg drops down the outside of the jaw base, turns under the gripper servo,
and becomes a plate holding the VL53L1X board sensor-down between the fins.

Why reuse the official mount: XLeRobot's Fin-Ray base is the stock wrist-roll part
with the finger cut off. Ray tests along the mount's two M3 screw axes hit the stock
and the XLeRobot part at the same depths (within 0.3 mm, the alignment error), so the
hex-nut recesses survived and the official mount should bolt on unchanged. VERIFY
with a test fit before printing the final one.

Frames: everything is designed in the GRIPPER body frame of the sim model (mm;
jaws close along +x, fingers point along -z), then moved into the mount's own STEP
frame, which is also its print orientation (print as oriented, tree supports, 40 %
infill like the original).

ASSUMED (no hardware yet), all parameters below:
  - camera hole spacing: MEASURED 28 x 28 mm (ruler, left edge to left edge), M2;
    the official mount has 27. The old holes are filled and new slotted ones drilled
    around the same centre. Change CAM_HOLE_SPACING and re-run if it doesn't fit.
  - ToF board: the user's "VL53L0/1XV2" breakout (25 x 10.7 mm, ears with 3 mm holes
    20 mm apart; sizes from the seller's drawing), screwed UNDER a plate, sensor down,
    with a wire groove under its pad row. Solder wires straight to the pads, no header.
"""
from __future__ import annotations

from pathlib import Path
import urllib.request

import cadquery as cq
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = HERE / "out"
VENDOR = HERE / "vendor"

MOUNT_STEP = VENDOR / "SO-ARM101_camera_wrist_mount.step"
MOUNT_URL = ("https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/"
             "141aea7bcac2744d92998e30268c413202a56f96/Optional/"
             "SO101_Wrist_Cam_Hex-Nut_Mount_32x32_UVC_Module/stl/SO-ARM101_camera_wrist_mount.step")

# Where the mount sits on the gripper (MJCF body `wrist_camera_mount` in `gripper`).
MOUNT_QUAT = (0.4997981226682881, -0.5001999599912927, 0.4998017973423795, -0.5001999599912927)
MOUNT_POS = (-15.0, 24.0, -31.5)

# ---- camera (mount STEP frame) -------------------------------------------------
CAM_HOLE_SPACING = 28.0                 # MEASURED 2026-12-13 with a ruler (official mount: 27). 32x32 board.
CAM_HOLE_SLOT = 0.8                     # holes stretched this much, outward from the pattern's centre:
                                        # forgives a +-0.4 mm error in the ruler measurement
CAM_HOLE_D = 2.0                        # M2 self-tapping into plastic
_CAM_HOLES_ORIG = ((-59.8, -28.6, 4.0), (-59.8, -28.6, 31.0), (-35.3, -40.0, 4.0), (-35.3, -40.0, 31.0))
_CAM_AXIS = np.array([-0.42, -0.91, 0.0]) / np.linalg.norm([-0.42, -0.91, 0.0])  # hole axis
_CAM_HOLE_LEN = 8.0

# ---- ToF (gripper frame, mm) ---------------------------------------------------
# Board: the common "VL53L0/1XV2" breakout (user's photo, 2026-12-13): 16 x 10.7 mm body with
# two round ears, 25 mm overall, two 3 mm holes 20 mm apart on the long centre line, 6 pads in
# a row along one long edge (VIN GND SCL SDA GPIO1 XSHUT), sensor ~3.7 mm in from the OTHER
# long edge, centred lengthwise. It hangs UNDER the plate, sensor down, long axis along y,
# held by two M2 screws through its ears; its pad edge faces +x, and a groove in the plate's
# underside gives the soldered wires room and leads them to the leg.
TOF_BOARD_W = 10.7                      # across (x)
TOF_BOARD_L = 25.0                      # along (y), ears included
TOF_BOARD_T = 1.6
TOF_HOLE_PITCH = 20.0                   # ear holes, on the board's centre line
TOF_SENSOR_IN = 3.7                     # sensor centre from the long edge without pads
TOF_CHIP_H = 1.0                        # sensor face below the board's front
TOF_CENTER_XY = (-2.0, 0.0)             # beam position; Fin-Ray grasps sit near x = 0..4
SERVO_FACE_Z = -35.8                    # gripper servo's face toward the fingers
PLATE_TOP_Z = -37.4                     # 0.5 mm under a ridge under the jaw base (z -36.9)
PLATE_T = 2.4
PLATE_MARGIN = 1.5                      # plate beyond the board all round
SCREW_PILOT_D = 1.7                     # M2 self-tapping into PLA
GROOVE_W, GROOVE_D = 3.5, 1.2           # wire groove under the pad row
LEG_T = 2.5                             # leg thickness (along y)
LEG_Y0 = 24.5                           # leg inner face: 0.8 mm outside the jaw base (y = 23.7)
LEG_TOP_Z = -27.5                       # overlaps the mount's lowest edge (z = -28) to fuse
_BOARD_CX = TOF_CENTER_XY[0] + (TOF_BOARD_W / 2 - TOF_SENSOR_IN)    # board centre x (pads at +x)
_BOARD_FRONT_Z = PLATE_TOP_Z - PLATE_T - TOF_BOARD_T
TOF_IN_GRIPPER_MM = (TOF_CENTER_XY[0], TOF_CENTER_XY[1], round(_BOARD_FRONT_Z - TOF_CHIP_H, 1))


def _rot(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


R_MOUNT, P_MOUNT = _rot(MOUNT_QUAT), np.array(MOUNT_POS)


def _gripper_to_mount() -> cq.Matrix:
    """Matrix taking gripper-frame geometry into the mount's STEP frame."""
    R = R_MOUNT.T
    t = -R @ P_MOUNT
    return cq.Matrix([[*R[0], t[0]], [*R[1], t[1]], [*R[2], t[2]]])


def _box(x0, x1, y0, y1, z0, z1) -> cq.Workplane:
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def tof_arm() -> cq.Workplane:
    """The leg + plate the ToF board screws under, in the gripper frame."""
    cx, cy = _BOARD_CX, TOF_CENTER_XY[1]
    w, l = TOF_BOARD_W, TOF_BOARD_L
    x0, x1 = cx - w / 2 - PLATE_MARGIN, cx + w / 2 + PLATE_MARGIN
    z0 = PLATE_TOP_Z - PLATE_T
    plate = _box(x0, x1, cy - l / 2 - PLATE_MARGIN, LEG_Y0 + LEG_T, z0, PLATE_TOP_Z)
    leg = _box(x0, x1, LEG_Y0, LEG_Y0 + LEG_T, z0, LEG_TOP_Z)
    arm = plate.union(leg)
    for sy in (-1, 1):                       # screw pilots through the ear holes
        hole = (cq.Workplane("XY").circle(SCREW_PILOT_D / 2).extrude(PLATE_T + 0.2)
                .translate((cx, cy + sy * TOF_HOLE_PITCH / 2, z0 - 0.1)))
        arm = arm.cut(hole)
    # wire groove under the pad row (+x edge), running out to the leg
    gx1 = cx + w / 2 + 0.3
    arm = arm.cut(_box(gx1 - GROOVE_W, gx1, cy - 8.0, LEG_Y0, z0 - 0.1, z0 + GROOVE_D))
    return arm


def _mount() -> cq.Workplane:
    if not MOUNT_STEP.exists():
        VENDOR.mkdir(exist_ok=True)
        print(f"downloading {MOUNT_URL}")
        urllib.request.urlretrieve(MOUNT_URL, MOUNT_STEP)
    return cq.importers.importStep(str(MOUNT_STEP))


def _rehole(m: cq.Workplane) -> cq.Workplane:
    """Fill the camera holes and drill them again at CAM_HOLE_SPACING (same centre)."""
    if abs(CAM_HOLE_SPACING - 27.0) < 1e-6 and CAM_HOLE_SLOT == 0:
        return m
    pts = np.array(_CAM_HOLES_ORIG)
    centre = pts.mean(axis=0)
    u = (pts[2] - pts[0]) / np.linalg.norm(pts[2] - pts[0])     # across the plate
    v = np.array([0.0, 0.0, 1.0])

    def cyl(p, d):
        p = np.asarray(p) - _CAM_AXIS * _CAM_HOLE_LEN / 2
        return cq.Workplane(cq.Plane(origin=tuple(p), xDir=tuple(u), normal=tuple(_CAM_AXIS))
                            ).circle(d / 2).extrude(_CAM_HOLE_LEN)
    for p in pts:
        m = m.union(cyl(p, CAM_HOLE_D + 0.6))
    s = CAM_HOLE_SPACING / 2
    for a in (-1, 1):
        for b in (-1, 1):
            radial = (a * u + b * v) / np.sqrt(2)              # from the pattern centre out to this hole
            for t in np.linspace(-CAM_HOLE_SLOT / 2, CAM_HOLE_SLOT / 2, 5):
                m = m.cut(cyl(centre + a * s * u + b * s * v + t * radial, CAM_HOLE_D))
    return m


def cam_tof_mount() -> cq.Workplane:
    arm = tof_arm().val().transformGeometry(_gripper_to_mount())
    return _rehole(_mount()).union(cq.Workplane().add(arm))


# ------------------------------------------------------------------ clearance check
def check_clearance(part: cq.Workplane) -> list[str]:
    """Overlap (mm^3) of the part with the gripper's other parts across the jaw range.
    Uses the sim meshes, so run `python -m jarvis_arm.tools.fetch_so101_model` first."""
    import trimesh
    from scipy.spatial.transform import Rotation as Rot

    assets = REPO / "third_party/so101_mjcf/assets"
    fin = REPO / "third_party/xlerobot_finray"
    v, f = part.val().tessellate(0.05, 0.2)
    mesh = trimesh.Trimesh(np.array([p.toTuple() for p in v]), np.array(f))
    mesh.vertices = mesh.vertices @ R_MOUNT.T + P_MOUNT          # into the gripper frame

    def stock_frame(path, R=np.diag([1, -1, -1]), t=(0, -0.218, 0.95)):
        m = trimesh.load(path)
        m.apply_scale(1000)
        m.vertices = m.vertices @ np.asarray(R).T + np.array(t)
        return m
    others = {"jaw base": stock_frame(fin / "xle_fixed_jaw_base.stl"),
              "gripper servo": stock_frame(assets / "sts3215_03a_v1.stl",
                                           _rot((0.707107, -0.707107, 0, 0)), (7.7, 0.1, -23.4))}
    mj = trimesh.load(fin / "xle_moving_jaw_base.stl")
    mj.apply_scale(1000)
    Rj = _rot((0.707107, 0.707107, 0, 0))
    for deg in (90, 45, 0, -10):
        m = mj.copy()
        Rz = Rot.from_euler("z", deg, degrees=True).as_matrix()
        m.vertices = ((m.vertices + [0, 0, 18.9]) @ Rz.T) @ Rj.T + np.array([20.2, 18.8, -23.4])
        others[f"moving jaw at {deg} deg"] = m
    report = []
    for name, other in others.items():
        try:
            vol = mesh.intersection(other).volume
        except Exception as e:  # noqa: BLE001 - non-manifold mesh: fall back to a point test
            pts = trimesh.sample.volume_mesh(mesh, 20000)
            vol = float(other.contains(pts).mean() * mesh.volume) if len(pts) else 0.0
            name += f" (point test: {type(e).__name__})"
        d = trimesh.proximity.signed_distance(other, mesh.vertices[::5])
        report.append(f"  {name:28s} overlap {vol:7.2f} mm^3, closest {-d.max():5.1f} mm")
    return report


def export(shape: cq.Workplane, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    for ext in ("stl", "step"):
        cq.exporters.export(shape, str(OUT / f"{name}.{ext}"))
    bb = shape.val().BoundingBox()
    print(f"{name}: {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm -> {OUT / name}.stl")


if __name__ == "__main__":
    part = cam_tof_mount()
    export(part, "cam_tof_mount")
    print(f"ToF beam origin in the gripper frame: {TOF_IN_GRIPPER_MM} mm")
    print("\n".join(check_clearance(part)))
