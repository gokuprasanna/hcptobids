"""
Compare hand-placed fiducials with the positions the head-model fit implies.

The 4D head frame is defined by the fiducials: origin midway between LPA and
RPA, x axis through the nasion, LPA and RPA in the xy plane (z = 0). Fitting
HCP's head model (``--method headmodel``) locates that frame in the MRI
without any fiducials, so it says where HCP's fiducials must have been:

- the nasion on the frame's +x axis;
- LPA and RPA in the frame's xy plane, mirror images of each other through
  the origin.

The frame doesn't fix how far along those directions the points are, and
moving them along the directions doesn't change the transform (as long as
the ears stay equally far from the origin). The suggested points are
therefore taken where the directions meet the scalp: the +x axis for the
nasion, and for the ears the direction of your own ear points, flattened
into the xy plane and made symmetric, at the mean of the two scalp
distances.

For each subject with hand-placed fiducials, this prints:

1. the cortex error of your transform against the head-model one;
2. each of your points' offset from the suggested point, in the head
   model's frame (forward, left, up, in mm), and the suggested points in MRI
   coordinates (mm), as shown in the X/Y/Z boxes of the coregistration
   window;
3. the cortex error a transform made from the suggested points would have.
   It should be close to 0: a check of this script, not of your points.

The head-model fit has its own error (about 1.4 mm median cortex error
against HCP's transform for 100307, see docs/COREGISTRATION_GUIDE.md), so
offsets of a millimetre or two aren't meaningful.

Needs each subject's HCP head model (``<id>_MEG_anatomy_headmodel.mat``,
from HCP's MEG anatomy package): it is the only remaining record of where
HCP's fiducials were. The pipeline itself doesn't need it; subjects without
one are skipped here, and their transform can still be made and checked
with check_coregistration.py.

Nothing in the dataset is changed. With ``--save``, the suggested points
are also written to ``bem/sub-<id>-fiducials-headmodel.fif``, next to your
own fiducials file, which isn't touched.

Usage:
    python scripts/compare_fiducials.py <bids_root> --anatomy-root <MEG-anatomy root>
        [--subjects-dir <SUBJECTS_DIR>] [--subjects ID ...] [--save]
"""

import argparse
from pathlib import Path
from typing import Dict, Optional

import mne
import numpy as np
from mne.io.constants import FIFF
from mne.transforms import apply_trans

from common import BTI_HEAD_TO_HEAD, find_subjects, get_subjects_dir
from create_transforms import bti_frame_from_fiducials, trans_from_hcp_headmodel

NAMES = {FIFF.FIFFV_POINT_LPA: "LPA", FIFF.FIFFV_POINT_NASION: "Nasion", FIFF.FIFFV_POINT_RPA: "RPA"}


def fiducials_path(subjects_dir: Path, subject_id: str, suffix: str = "") -> Path:
    """``<SUBJECTS_DIR>/sub-<id>/bem/sub-<id>-fiducials<suffix>.fif``."""
    fs_subject = f"sub-{subject_id}"
    return subjects_dir / fs_subject / "bem" / f"{fs_subject}-fiducials{suffix}.fif"


def read_fiducials_mri(fname: Path) -> Dict[str, np.ndarray]:
    """Nasion, LPA and RPA from a fiducials file, in MRI coordinates (m)."""
    dig, coord_frame = mne.io.read_fiducials(fname)
    if coord_frame != FIFF.FIFFV_COORD_MRI:
        raise ValueError(f"{fname}: fiducials aren't in MRI coordinates")
    points = {NAMES[d["ident"]]: np.asarray(d["r"]) for d in dig
              if d["kind"] == FIFF.FIFFV_POINT_CARDINAL and d["ident"] in NAMES}
    missing = set(NAMES.values()) - set(points)
    if missing:
        raise ValueError(f"{fname}: missing {', '.join(sorted(missing))}")
    return points


def ray_hits_surface(origin: np.ndarray, direction: np.ndarray, rr: np.ndarray,
                     tris: np.ndarray) -> Optional[np.ndarray]:
    """
    Outermost point where a ray from ``origin`` meets a triangle mesh.

    Möller–Trumbore intersection against every triangle. Returns None if the
    ray misses the mesh, e.g. where the face was removed from the MRI.
    """
    direction = direction / np.linalg.norm(direction)
    v0, v1, v2 = rr[tris[:, 0]], rr[tris[:, 1]], rr[tris[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    p = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    inv_det = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = origin - v0
    u = np.einsum("ij,ij->i", s, p) * inv_det
    q = np.cross(s, e1)
    v = (q @ direction) * inv_det
    t = np.einsum("ij,ij->i", e2, q) * inv_det
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    if not hit.any():
        return None
    return origin + t[hit].max() * direction


def suggested_fiducials(points_mri: Dict[str, np.ndarray], bti_to_mri: np.ndarray,
                        scalp: dict) -> Dict[str, np.ndarray]:
    """
    Fiducials consistent with a 4D head frame located in the MRI, on the scalp.

    Parameters
    ----------
    points_mri : dict
        Hand-placed ``Nasion``, ``LPA``, ``RPA`` in MRI coordinates (m). Only
        their ear directions are used.
    bti_to_mri : array (4, 4)
        4D head -> MRI transform (m), e.g. from the head-model fit.
    scalp : dict
        Scalp surface with ``rr`` (MRI, m) and ``tris``.

    Returns
    -------
    dict
        Suggested ``Nasion``, ``LPA``, ``RPA`` in MRI coordinates (m).
    """
    mri_to_bti = np.linalg.inv(bti_to_mri)
    origin = bti_to_mri[:3, 3]
    lpa, rpa = apply_trans(mri_to_bti, points_mri["LPA"]), apply_trans(mri_to_bti, points_mri["RPA"])
    ear = (lpa - rpa) / 2  # toward the left ear; symmetric about the origin
    ear[2] = 0             # in the xy plane
    directions = {"Nasion": np.array([1.0, 0.0, 0.0]), "LPA": ear, "RPA": -ear}

    unit, dist = {}, {}
    for name, direction_bti in directions.items():
        unit[name] = bti_to_mri[:3, :3] @ direction_bti / np.linalg.norm(direction_bti)
        point = ray_hits_surface(origin, unit[name], scalp["rr"], scalp["tris"])
        # No scalp in that direction (defaced): keep the hand-placed distance.
        dist[name] = np.linalg.norm((point if point is not None else points_mri[name]) - origin)
    # The origin is midway between the ears, so both must be equally far from it. The scalp
    # isn't exactly symmetric: use the mean distance, which leaves each ear point up to half the
    # asymmetry off the scalp.
    dist["LPA"] = dist["RPA"] = (dist["LPA"] + dist["RPA"]) / 2
    return {name: origin + dist[name] * unit[name] for name in directions}


def trans_from_points(points_mri: Dict[str, np.ndarray]) -> np.ndarray:
    """Head -> MRI transform (m) from fiducials, as ``create_transforms --method fiducials`` does."""
    mri_to_bti = bti_frame_from_fiducials(points_mri["Nasion"], points_mri["LPA"], points_mri["RPA"])
    return np.linalg.inv(mri_to_bti) @ np.linalg.inv(BTI_HEAD_TO_HEAD)


def cortex_error_mm(trans: np.ndarray, reference: np.ndarray, cortex_mri: np.ndarray) -> np.ndarray:
    """How far ``trans`` puts each cortex point from where ``reference`` puts it, in mm."""
    moved = apply_trans(trans @ np.linalg.inv(reference), cortex_mri)
    return np.linalg.norm(moved - cortex_mri, axis=1) * 1e3


def write_fiducials(fname: Path, points_mri: Dict[str, np.ndarray]):
    """Write fiducials (MRI coordinates, m) in the format ``mne coreg`` saves."""
    idents = {name: ident for ident, name in NAMES.items()}
    dig = [{"kind": FIFF.FIFFV_POINT_CARDINAL, "ident": idents[name], "r": points_mri[name],
            "coord_frame": FIFF.FIFFV_COORD_MRI} for name in ("LPA", "Nasion", "RPA")]
    mne.io.write_fiducials(fname, dig, FIFF.FIFFV_COORD_MRI, overwrite=True)


def compare_subject(subject_id: str, anatomy_root: Path, subjects_dir: Path,
                    save: bool = False) -> bool:
    """Print the comparison for one subject. Returns False if it can't be done."""
    fs_subject = f"sub-{subject_id}"
    print(f"\n=== Fiducials check for {fs_subject} ===")
    fid_file = fiducials_path(subjects_dir, subject_id)
    if not fid_file.exists():
        print(f" No hand-placed fiducials: {fid_file}")
        return False
    try:
        reference, details = trans_from_hcp_headmodel(subject_id, anatomy_root, subjects_dir)
    except FileNotFoundError as e:
        print(f" {e}")
        print(" Skipped: this check needs HCP's head model. The transform doesn't; check it with "
              "check_coregistration.py.")
        return False

    bem_dir = subjects_dir / fs_subject / "bem"
    scalp = mne.read_bem_surfaces(bem_dir / f"{fs_subject}-head.fif", verbose="error")[0]
    src = mne.read_source_spaces(bem_dir / f"{fs_subject}-ico-4-src.fif", verbose="error")
    cortex = np.vstack([s["rr"][s["vertno"]] for s in src])

    manual = read_fiducials_mri(fid_file)
    bti_to_mri = reference @ BTI_HEAD_TO_HEAD
    suggested = suggested_fiducials(manual, bti_to_mri, scalp)

    print(f" Your fiducials: {fid_file}")
    print(f" Head-model fit residual: median {details['FitDistanceMedianMM']} mm")
    err = cortex_error_mm(trans_from_points(manual), reference, cortex)
    print(f" Cortex error of your transform vs head model: median {np.median(err):.1f} mm, "
          f"max {err.max():.1f} mm")

    rotation = np.linalg.inv(bti_to_mri)[:3, :3]
    print(" Your points minus the suggested ones, in the head model's frame (mm):")
    print(f"   {'':8s}{'forward':>9s}{'left':>8s}{'up':>8s}{'total':>8s}"
          f"    suggested MRI x, y, z (mm)")
    for name in ("Nasion", "LPA", "RPA"):
        diff = rotation @ (manual[name] - suggested[name]) * 1e3
        xyz = ", ".join(f"{c:.1f}" for c in suggested[name] * 1e3)
        print(f"   {name:8s}{diff[0]:9.1f}{diff[1]:8.1f}{diff[2]:8.1f}{np.linalg.norm(diff):8.1f}"
              f"    {xyz}")
    print("   For the nasion only left/up affect the transform; moving it along"
          " the forward axis doesn't.")

    check = cortex_error_mm(trans_from_points(suggested), reference, cortex)
    print(f" Transform from the suggested points vs head model: median {np.median(check):.2f} mm "
          f"(should be about 0)")

    if save:
        out = fiducials_path(subjects_dir, subject_id, "-headmodel")
        write_fiducials(out, suggested)
        print(f" Saved suggested points to {out}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Compare hand-placed fiducials with those implied by HCP's head model")
    parser.add_argument("bids_root", type=Path, help="BIDS root directory")
    parser.add_argument("--anatomy-root", type=Path, required=True,
                        help="HCP MEG anatomy root containing <id>/MEG/anatomy/")
    parser.add_argument("--subjects-dir", type=Path, default=None,
                        help="FreeSurfer SUBJECTS_DIR (default: <bids_root>/derivatives/freesurfer)")
    parser.add_argument("--subjects", nargs="+",
                        help="Subject IDs (default: every subject with hand-placed fiducials)")
    parser.add_argument("--save", action="store_true",
                        help="Also write the suggested points to bem/sub-<id>-fiducials-headmodel.fif")
    args = parser.parse_args()

    subjects_dir = get_subjects_dir(args.bids_root, args.subjects_dir)
    subjects = args.subjects or [s for s in find_subjects(args.bids_root)
                                 if fiducials_path(subjects_dir, s).exists()]
    if not subjects:
        print("No subjects with hand-placed fiducials")
    for subject_id in subjects:
        compare_subject(subject_id, args.anatomy_root, subjects_dir, args.save)


if __name__ == "__main__":
    main()
