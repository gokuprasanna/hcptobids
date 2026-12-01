# Tutorial: one HCP subject, from raw data to source-ready BIDS

This tutorial runs the whole `hcptobids` workflow on one Human Connectome Project (HCP) subject, **100307**,
and explains each step along the way. You convert the raw MEG and MRI to BIDS, reconstruct the anatomy, build
the head model, line up the MEG with the MRI, and check the alignment.

It takes about 1.5 hours, about 30 minutes of which is FreeSurfer running. Use that time for the inspection in
step 4.

By the end you will know:

- why HCP data needs special handling for MEG–MRI coregistration;
- what `dev_head_t` and `trans` are, and how to check them;
- how three landmarks placed on the MRI give the MEG–MRI transform, and what limits its accuracy.

The commands alone are in [README.md](../README.md). The full reasoning, coordinate frames and other
coregistration methods are in [COREGISTRATION_GUIDE.md](COREGISTRATION_GUIDE.md).

---

## 0. Background

To estimate where in the brain an MEG signal comes from, you need to know where the sensors were relative to
the brain. That takes two transforms:

```
MEG sensors ──dev_head_t──▶ head coordinates ──trans──▶ MRI coordinates ──▶ brain surfaces, head model
             (per run,                         (per subject,
              in the MEG file)                  derivatives/mne/)
```

- **`dev_head_t`** says where the head was inside the helmet during a run. The MEG system measures it at the
  start of each run.
- **`trans`** says where the head is in the MRI. Normally it comes from fitting a digitized head shape onto the
  MRI scalp.

**What is different about HCP:** HCP removed the digitized head shape and fiducials from the public data,
because they reveal the face, so `trans` can't be fitted from the raw data. But the MEG head frame is *defined*
by three landmarks: the nasion and the two ear points. We reconstruct the head from the raw MRI ourselves and
mark those landmarks on it by hand. That gives `trans`.

---

## 1. Setup

Install the Python environment and FreeSurfer as described in [INSTALL.md](INSTALL.md). Then get subject
100307's data from HCP into one folder, laid out as in
[README.md, Input data](../README.md#input-data).

Open a terminal, activate the Python environment, and set these variables. Replace the `/path/to/...` parts
with the real locations. Write to a new output folder, so you don't overwrite an existing dataset.

```bash
export HCP_DIR=/path/to/hcp-data                 # holds MEG-StoryMath/, emptyroom/, Structural/
export BIDS_ROOT=/path/to/tutorial-bids          # your BIDS dataset (created in step 2)
export FREESURFER_HOME=/path/to/freesurfer       # contains SetUpFreeSurfer.sh
cd /path/to/hcptobids                            # run everything from here
```

Every command and Python snippet below uses these variables. Start Python **from this terminal**, so it sees
them.

Look at the inputs:

```bash
ls $HCP_DIR/MEG-StoryMath/100307/unprocessed/MEG/    # 8-StoryM, 9-StoryM: the task runs
ls $HCP_DIR/emptyroom/100307/unprocessed/MEG/        # 1-Rnoise (empty room), 2-Pnoise (participant present)
ls $HCP_DIR/Structural/100307/unprocessed/3T/        # raw T1w and T2w
```

> **Checkpoint 1.** All three folders exist.

Steps 4 and 7 have optional parts that use HCP's MEG anatomy package (a processed file, not needed by the
pipeline). If you have it, put it in `$HCP_DIR/MEG-anatomy/100307/MEG/anatomy/`.

---

## 2. Look at the raw MEG, then convert everything to BIDS

### 2a. What's in the raw file?

```python
import os, mne
run = f"{os.environ['HCP_DIR']}/MEG-StoryMath/100307/unprocessed/MEG/8-StoryM/4D/"
raw = mne.io.read_raw_bti(run + "c,rfDC", run + "config", head_shape_fname=None, preload=False)

print(raw.info["dig"])          # digitized points
print(raw.info["dev_head_t"])   # device -> head as MNE built it
print(raw.info["dev_ctf_t"])    # device -> head as the 4D system stored it
```

> **Checkpoint 2a.** `dig` is `None` and `dev_head_t` is the identity matrix. `dev_ctf_t` is **not** the
> identity: it holds the real head position.

**Question 1.** What would happen to a source analysis if `dev_head_t` stayed the identity?
*(Hint: where would MNE think the head is?)*

### 2b. Convert

```bash
python scripts/hcp2bids.py $HCP_DIR/MEG-StoryMath $HCP_DIR/Structural $BIDS_ROOT \
    --noise-root $HCP_DIR/emptyroom --subjects 100307
```

This writes the task runs, the noise recordings and the raw T1w/T2w. It also rebuilds `dev_head_t` from
`dev_ctf_t` (`restore_head_position` in `hcp2bids.py`) and links each task run to its empty-room recording.

```bash
find $BIDS_ROOT -type f | sort
grep AssociatedEmptyRoom $BIDS_ROOT/sub-100307/meg/*_meg.json
```

Check the head position that was written:

```python
import os, mne, numpy as np
bids_root = os.environ["BIDS_ROOT"]
for run in (8, 9):
    info = mne.io.read_info(f"{bids_root}/sub-100307/meg/sub-100307_task-storymath_run-{run}_meg.fif",
                            verbose="error")
    t = info["dev_head_t"]["trans"]
    angle = np.degrees(np.arccos((np.trace(t[:3, :3]) - 1) / 2))
    print(run, "translation (cm):", (t[:3, 3] * 100).round(2), " rotation (deg):", angle.round(1))
```

> **Checkpoint 2b.** Both runs show a translation of a few centimetres and a rotation of a few degrees: the
> head was not at the device origin. The two runs differ slightly, because the participant moved between them.

---

## 3. Start FreeSurfer (the slow part)

FreeSurfer reconstructs the brain surfaces from the T1w image that step 2 wrote to `anat/`. Start it in a
**second terminal** with the same variables set, and carry on in the first one:

```bash
python scripts/run_freesurfer.py $BIDS_ROOT --subjects 100307 --n-threads 8
```

Follow the progress with:

```bash
tail -f $BIDS_ROOT/derivatives/freesurfer/sub-100307/scripts/recon-all-status.log
```

> **Checkpoint 3.** The log ends with `recon-all -s sub-100307 finished without error`. With 8 threads this
> takes about half an hour.

---

## 4. Look at HCP's head model (optional, while FreeSurfer runs)

This needs the MEG anatomy package. The pipeline doesn't use it, but it shows what HCP made with the head
shape it withheld, and step 7 uses it to measure how accurate your landmarks are.

```python
import os, numpy as np, scipy.io
fname = f"{os.environ['HCP_DIR']}/MEG-anatomy/100307/MEG/anatomy/100307_MEG_anatomy_headmodel.mat"
hm = scipy.io.loadmat(fname, squeeze_me=True, struct_as_record=False)["headmodel"]

print(hm.type, hm.unit, hm.coordsys)              # model type, units, coordinate system
print(hm.bnd.pnt.shape, hm.bnd.tri.shape)          # vertices, triangles
print("extent (mm):", np.ptp(hm.bnd.pnt, axis=0).round(1))
print("centre (mm):", hm.bnd.pnt.mean(axis=0).round(1))
```

> **Checkpoint 4.** The model is `singleshell`, in `mm`, in the `bti` (4D head) frame: one closed surface of a
> few thousand vertices. Its extent is brain-sized, and its centre is a few centimetres above the origin.

**Question 2.** In the `bti` frame, x points to the nose and y to the left ear. Which axis has the largest
extent, and does that make sense for a brain? Why is the centre *above* the origin?

**Question 3.** This surface is in MEG head coordinates. Why does that make it useful for checking a
coregistration, even though it came from HCP's processing and not from our MRI?

---

## 5. Head model and transform

Wait for checkpoint 3 (FreeSurfer finished), then build the head model:

```bash
python scripts/make_head_model.py $BIDS_ROOT --subjects 100307
```

This makes the scalp surface you place the landmarks on. Now place them: follow step 2 of
[MANUAL_COREGISTRATION.md](MANUAL_COREGISTRATION.md#step-2-mark-the-landmarks-in-eelbrains-coregistration-window)
(this needs a display), finishing with **Save MRI Fid.** Then build the transform:

```bash
python scripts/create_transforms.py $BIDS_ROOT --subjects 100307
ls $BIDS_ROOT/derivatives/freesurfer/sub-100307/bem $BIDS_ROOT/derivatives/mne/sub-100307/meg
```

> **Checkpoint 5.** `bem/` contains `sub-100307-fiducials.fif`, `sub-100307-inner_skull-bem-sol.fif` and
> `sub-100307-ico-4-src.fif`. `mne/sub-100307/meg/` contains `sub-100307_trans.fif` and a `.json` sidecar whose
> `Method` is `fiducials` and whose `Fiducials` entry names your saved file.

---

## 6. Check the alignment

```bash
python scripts/check_coregistration.py $BIDS_ROOT --subjects 100307
```

The output has one sensor-to-scalp line per run. The pictures (`*_coreg.png`) go next to the transform, in
`$BIDS_ROOT/derivatives/mne/sub-100307/meg/`. If you have the MEG anatomy package, add
`--anatomy-root $HCP_DIR/MEG-anatomy` for one more line, comparing HCP's head model with our brain surface.

> **Checkpoint 6.** No sensors are inside the scalp, and the nearest sensors are a few centimetres from it.
> In the pictures, the head sits upright and centred in the grey helmet, with the sensors (black dots) all
> around it.

How to read the numbers:

- **Sensors inside the scalp**, or a minimum distance of only a few millimetres, means the alignment is wrong.
- The head-model line, if you asked for it, shows how far HCP's surface lands from ours through your
  transform. Two surfaces made by different software differ by a few millimetres even when the alignment is
  right; much more means your landmarks are off.
- The face is missing from the scalp because HCP defaces its MRIs. That's expected.

These checks can't tell you whether your landmarks are where HCP's were. If you have the MEG anatomy package,
`compare_fiducials.py` can: it prints how far each of your landmarks is from where HCP's head model says it
should be. See [MANUAL_COREGISTRATION.md, step 6](MANUAL_COREGISTRATION.md#step-6-optional-compare-your-landmarks-with-the-head-model).
Without the head model, the transform is made and checked the same way, but its accuracy can't be measured.

With a display, you can also look at the alignment interactively:

```python
import os, mne
bids_root = os.environ["BIDS_ROOT"]
info = mne.io.read_info(f"{bids_root}/sub-100307/meg/sub-100307_task-storymath_run-8_meg.fif")
mne.viz.plot_alignment(info, trans=f"{bids_root}/derivatives/mne/sub-100307/meg/sub-100307_trans.fif",
                       subject="sub-100307", subjects_dir=f"{bids_root}/derivatives/freesurfer",
                       surfaces=dict(head=0.4, brain=1.0), meg=("helmet", "sensors"), coord_frame="mri")
```

**Question 4.** The sensor-to-scalp check uses `dev_head_t`, `trans` and our scalp surface. The head-model
comparison uses only `trans` and our brain surface. Which errors can each one catch?

---

## 7. Exercise: how sensitive is the result?

Run this from the `hcptobids` folder. It makes the transform two other ways and measures how far each moves the
cortex compared with your `trans` file. Your `trans` file isn't changed.

```python
import os, sys, numpy as np, mne
from pathlib import Path
from mne.io.constants import FIFF
from mne.transforms import apply_trans
sys.path.insert(0, "scripts")    # the hcptobids code
import create_transforms as ct

anat = Path(os.environ["HCP_DIR"]) / "MEG-anatomy"
sd = Path(os.environ["BIDS_ROOT"]) / "derivatives/freesurfer"

trans = mne.read_trans(sd.parent / "mne/sub-100307/meg/sub-100307_trans.fif")["trans"]
src = mne.read_source_spaces(sd / "sub-100307/bem/sub-100307-ico-4-src.fif", verbose="error")
cortex_mri = np.vstack([s["rr"][s["vertno"]] for s in src])
cortex_head = apply_trans(np.linalg.inv(trans), cortex_mri)

def cortex_error(other, name):
    err = np.linalg.norm(apply_trans(other, cortex_head) - cortex_mri, axis=1) * 1000
    print(f"{name:24s} cortex moves: median {np.median(err):.1f} mm, max {err.max():.1f} mm")

# (a) MNE's MNI-based landmark estimate: the markers the coregistration window starts with.
dig = mne.coreg.get_mni_fiducials("sub-100307", subjects_dir=sd, verbose="error")
p = {d["ident"]: d["r"] for d in dig}
mri_to_bti = ct.bti_frame_from_fiducials(p[FIFF.FIFFV_POINT_NASION], p[FIFF.FIFFV_POINT_LPA],
                                         p[FIFF.FIFFV_POINT_RPA])
cortex_error(np.linalg.inv(mri_to_bti) @ np.linalg.inv(ct.BTI_HEAD_TO_HEAD), "MNI estimate")

# (b) Optional, with the MEG anatomy package: fit HCP's head model to our brain surface instead.
if anat.exists():
    hcp = ct.read_hcp_headmodel_bti(anat, "100307")
    ours = mne.read_surface(sd / "sub-100307/bem/brain.surf")[0] / 1000
    bti_to_mri, _ = ct.fit_headmodel(hcp, ours)
    cortex_error(bti_to_mri @ np.linalg.inv(ct.BTI_HEAD_TO_HEAD), "HCP head model")
```

> **Checkpoint 7.** Both lines show the cortex moving by millimetres to centimetres. The head-model line, if
> you have it, is the closest thing to a measured error for your landmarks.

**Question 5.** Your landmarks and the MNI estimate both define the same frame from three points. Why can a
few millimetres of difference in the ear points move cortex far from the ears by more than that?

**Question 6.** What would you write in the methods section of a paper about the accuracy of this transform?

**Optional, with a display:** move one ear point by a few millimetres in the coregistration window, save, and
rerun `create_transforms.py` and this exercise. How much does the cortex move? (Restore your original points
afterwards.)

If something fails, see [README.md, Troubleshooting](../README.md#troubleshooting).

---

## Points of discussion

1. MNE would place the head at the device origin, centimetres from where it really was. Every source would be
   mislocated, and differently in each run.
2. x (front to back) is longest, as expected for a brain. The 4D head frame's origin is midway between the ear
   points, which sit low on the head, so most of the brain lies above it.
3. MEG head coordinates are the frame the MEG sensors are expressed in (through `dev_head_t`). If the same
   surface lands on our brain surface through our `trans`, the transform puts the MEG head frame in the right
   place in the MRI. HCP made the surface with the head shape they later withheld, so it is an independent
   reference.
4. The sensor-to-scalp check catches errors anywhere in the chain, including `dev_head_t`, but only gross ones,
   since the sensors are centimetres from the scalp. The head-model comparison catches landmark errors at the
   millimetre level, but says nothing about `dev_head_t`.
5. The landmarks define the axes. The ear points are only about 15 cm apart, so a small error in their height or
   depth tilts the whole frame, and the error grows with distance from the axis, for example at the top of the
   head. A uniform height error shifts every point by that much.
6. That the transform was made from hand-placed landmarks with no digitized head shape, how the ear points were
   placed, and, if measured, how far it is from a reference such as HCP's head model. Treat it as approximate.
