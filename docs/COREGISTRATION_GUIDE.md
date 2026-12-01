# HCP MEG → BIDS with MEG–MRI coregistration: how it works

This guide explains how the `hcptobids` workflow is built and why each step is the way it is. It also covers
alternative methods for subjects with different HCP files. For the commands alone, see
[README.md](../README.md); for a hands-on run through one subject, [TUTORIAL.md](TUTORIAL.md);
for installation, [INSTALL.md](INSTALL.md).

All numbers come from subject **100307**.

---

## 1. The goal

Turn unprocessed HCP StoryM MEG data into a BIDS dataset that is ready for source-space analysis with each
subject's **own** MRI. The input and output folders are listed in [README.md](../README.md#input-data).

Source analysis needs three things to agree:

1. where the head was inside the MEG helmet (**device → head**, stored per run in the MEG file);
2. where the head is in the MRI (**head → MRI**, the `trans` file);
3. a head model (BEM) and source space built from **the same MRI** the `trans` points into.

The pipeline uses only HCP's **unprocessed** MEG and MRI. By default it uses no processed HCP files; two
optional methods use files from HCP's "MEG anatomy" package (section 5).

## 2. The core problem

MEG–MRI coregistration normally works like this. The fiducials (nasion, left and right ear points) and a few
hundred points on the scalp are digitized during the MEG session. That head shape is then fitted to the scalp
surface from the MRI.

**HCP removed the digitized head shape (`hs_file`) from the public raw MEG**, because it contains the face.
Reading the raw data shows this:

```python
raw = mne.io.read_raw_bti(".../8-StoryM/4D/c,rfDC", ".../4D/config", head_shape_fname=None)
raw.info["dig"]          # None: no fiducials, no head shape
raw.info["dev_head_t"]   # identity: MNE had nothing to build it from
raw.info["dev_ctf_t"]    # NOT identity: the real head position is still in the file
```

The head *position* survives in the raw data, but nothing there links the head to the MRI. HCP made that link
with the head shape before removing it, and two of their processed files carry the result:

- `<id>_MEG_anatomy_transform.txt` holds matrices from the MEG head frame into HCP's **processed** MRI spaces;
- `<id>_MEG_anatomy_headmodel.mat` holds a brain-envelope surface **in the MEG head frame**.

The default method uses neither. The 4D head frame is *defined* by three landmarks: origin midway between the
ear points, x axis through the nasion. Marking the same three landmarks on the subject's MRI therefore gives the
head → MRI transform, from unprocessed data alone. Its accuracy depends on placing the points where HCP's
technicians placed theirs (section 5).

## 3. Coordinate frames

| Frame | Defined by | Units | Where it appears |
|---|---|---|---|
| 4D device | the MEG dewar | m | raw `c,rfDC` |
| 4D head ("bti", "ctf_head") | fiducials: origin midway between the ears, **x → nasion, y → left ear**, z up (ALS) | m in MNE, **mm** in HCP files | `dev_ctf_t`, `headmodel.mat`, `transform.txt` |
| Neuromag-style device ("meg") | MNE's conversion of the 4D device frame: rotate 90° about z, shift by (0, 0.02, 0.11) m | m | channel positions after `read_raw_bti(convert=True)` |
| **head** (this project) | the 4D head frame rotated 90° about z → RAS: x → right ear, y → nasion | m | `dev_head_t`, `trans.fif` |
| FreeSurfer scanner RAS | scanner coordinates of the raw T1w | mm | `orig.mgz` header, BIDS `anat/` |
| FreeSurfer surface RAS ("mri", tkr) | FreeSurfer's centred frame | mm on disk, m in MNE | surfaces, `trans.fif` |

The project's "head" frame is the 4D head frame turned into RAS by a pure rotation (`common.BTI_HEAD_TO_HEAD`).
Strictly, a Neuromag head frame puts the x axis exactly through both ear points, and that can differ from this
frame by a small angle. It doesn't matter here, because both `dev_head_t` and `trans` are defined against the
*same* frame, so the angle cancels out.

---

## 4. The workflow, step by step

### Step 1: Raw data to BIDS (`hcp2bids.py`)

- **Task MEG.** Each StoryM run is written as FIF with events taken from the trigger channel.
- **Noise.** HCP records two noise recordings per session. Rnoise is the empty room. Pnoise is recorded
  with the participant in the MEG but no task. Both go under `sub-emptyroom/ses-<date>`, told apart by `acq-`.
  Every subject has their own noise recordings, so several subjects can share a date; `run-<HHMM>` (the
  recording's start time, UTC) keeps each recording in its own file. MNE-BIDS requires an empty-room session to
  be the date alone, so the time can't go in the session label. Each subject's Rnoise is linked to their task
  runs as `AssociatedEmptyRoom`.
- **MRI.** The raw `T1w_MPR1` and `T2w_SPC1` go to `anat/`.

### Step 2: Restore the head position (device → head)

MNE's BTi reader builds `dev_head_t` from the head shape file. Without that file it falls back to the identity,
which places the head at the device origin. In MNE's source (`mne/_fiff/_digitization.py`), the transform it
would have built is:

```
dev_head_t = ctf_head_t  @  dev_ctf_t  @  inv(bti_dev_t)
             (4D head →     (4D device →   (Neuromag device →
              head)          4D head)        4D device)
```

`dev_ctf_t` is in the file, and `bti_dev_t` is MNE's fixed device conversion. `ctf_head_t` normally comes
from the digitized fiducials. Here it is replaced by the fixed 4D→RAS rotation, which defines the project's
"head" frame. This is `hcp2bids.restore_head_position()`, applied to every task run during step 1.

**Validation:** HCP's FieldTrip-preprocessed StoryM data stores the sensor positions in 4D head coordinates
(`data.grad.chanpos`). Our sensor positions, mapped through the new `dev_head_t` and back into 4D head
coordinates, matched them to **0.000 mm for all 248 sensors in both runs**.

### Step 3: FreeSurfer on the raw T1w (`run_freesurfer.py`)

`recon-all` runs on the BIDS `anat/` T1w. If there are several T1w runs, recon-all averages them. The result
is written to `derivatives/freesurfer/sub-<id>` and shares its scanner space with the BIDS `anat/` images.
It took 28 minutes with 8 threads.

### Step 4: Head model (`make_head_model.py`)

In `derivatives/freesurfer/sub-<id>/bem/`:

- watershed surfaces, including `sub-<id>-head.fif` (scalp, where the landmarks are placed in step 5) and
  `brain.surf` (used by `--method headmodel`);
- single-layer BEM `sub-<id>-inner_skull-bem.fif` and its solution `-bem-sol.fif` (one layer is enough for
  MEG);
- source space `sub-<id>-ico-4-src.fif`;
- a link to FreeSurfer's `fsaverage`, for morphing.

### Step 5: Landmarks and transform (`create_transforms.py`, `--method fiducials`)

The nasion, LPA and RPA are placed by hand on the scalp in eelbrain's coregistration window (`mne coreg`) and
saved with **Save MRI Fid.** as `derivatives/freesurfer/sub-<id>/bem/sub-<id>-fiducials.fif`
([MANUAL_COREGISTRATION.md](MANUAL_COREGISTRATION.md) has the steps). `create_transforms.py` then builds the 4D
head frame from them (`bti_frame_from_fiducials`) and writes
`trans = inv(MRI → 4D head) @ inv(BTI_HEAD_TO_HEAD)` as `derivatives/mne/sub-<id>/meg/sub-<id>_trans.fif`,
where eelbrain reads it. The JSON sidecar records the method and the fiducials file. A subject with no saved
fiducials fails rather than falling back to an estimate.

### Step 6: Check (`check_coregistration.py`)

| Check | What it tests |
|---|---|
| Sensor-to-scalp distance, **0 sensors inside the scalp** | the whole chain: head position, trans, our surfaces |
| Pictures `derivatives/mne/sub-<id>/meg/*_coreg.png`: head upright and centred in the helmet | gross errors |
| With `--anatomy-root`: HCP's head model vs our brain surface | the landmarks, independently, if the subject has a head model |

The first two are sanity checks: a transform that is a centimetre off can pass them. See section 5 for the
accuracy measured on 100307.

**Pitfalls:**

- HCP's MRIs are defaced, so the scalp surface has no face. The nasion is usually still visible; this doesn't
  matter for a single-layer MEG BEM.
- MNE's 3D plotting needs a working Qt display, so `check_coregistration.py` renders with plain pyvista
  offscreen.

---

## 5. Methods and their accuracy

`create_transforms.py --method` chooses how to get the transform:

| Method | Uses | Needs |
|---|---|---|
| `fiducials` (default) | hand-placed landmarks on the MRI | nothing beyond the unprocessed data |
| `headmodel` | HCP's head model, fitted to our brain surface | `<id>_MEG_anatomy_headmodel.mat`, `--anatomy-root` |
| `transform` | HCP's own coregistration | `transform.txt` and a FreeSurfer recon of HCP's processed T1w, `--anatomy-root` |

Accuracy on 100307, compared with HCP's transform:

| Method | Cortex, median (max) | Sensors, median (max) |
|---|---|---|
| `fiducials`, hand-placed (best of three attempts, vs `headmodel`) | 11 mm | not measured |
| `fiducials`, MNI-estimated points | 15.0 (18.9) mm | not measured |
| `headmodel` | 1.4 (2.6) mm | 2.2 (4.0) mm |
| `transform` | reference | reference |

### `--method fiducials` (default)

The 4D head frame is defined by the nasion and ear points (origin midway between the ears, x through the
nasion, y toward the left ear). Marking those three points on the MRI therefore defines the transform.

- It uses `derivatives/freesurfer/sub-<id>/bem/sub-<id>-fiducials.fif`. Make it in `mne coreg` or eelbrain's
  coregistration window: load the subject, place the three points on the scalp, then click **Save MRI Fid.**
  Step by step: [MANUAL_COREGISTRATION.md](MANUAL_COREGISTRATION.md).
- MNE's MNI-based estimate (`mne.coreg.get_mni_fiducials`, the starting markers in the window) was about
  **15 mm** off for 100307. The script doesn't use it; it's only available from Python
  (`trans_from_fiducials(..., allow_estimate=True)`), for checking that the pipeline runs.
- Hand-placed fiducials did better on 100307: about 11 mm (median) in the best of three attempts. Accuracy
  depends on placing the points where HCP's technicians placed their coils, and there is no head shape to
  refine the result. The ear points were the main error, about 1 cm lower than HCP's; see
  [MANUAL_COREGISTRATION.md](MANUAL_COREGISTRATION.md#how-accurate-is-it). Treat results as approximate and
  say so in any publication.
- `compare_fiducials.py` measures how far each hand-placed landmark is from where the head-model fit implies
  HCP's was: the nasion on the frame's +x axis, the ear points in its xy plane, symmetric about the origin
  (each snapped to the scalp along that direction; the distance along it doesn't affect the transform). It
  needs the subject's `headmodel.mat`, the only remaining record of HCP's landmarks. The transform doesn't: a
  subject without a head model is coregistered the same way, but its accuracy can't be measured.

### `--method headmodel`

HCP's `headmodel.mat` is a FieldTrip single-shell model: 5000 vertices in 4D head coordinates, in mm. It is an
envelope of the brain, not the inner skull. It is fitted onto our watershed `brain.surf` with rigid ICP
(`fit_surface_icp`):

1. **Start:** rotate 4D head axes to RAS (head upright) and match the two surfaces' centres.
2. **Iterate:** pair each HCP vertex with its nearest `brain.surf` vertex, drop the worst 10% of pairs, then
   solve for the best rotation and translation (Kabsch/SVD). Repeat until the transform stops changing.
3. **Combine:** `trans = (4D head → MRI from ICP) @ inv(BTI_HEAD_TO_HEAD)`. The JSON sidecar records the
   method and fit residuals.

It works with a FreeSurfer reconstruction from any T1w of the subject. Run `make_head_model.py` before
`create_transforms.py`, so that `bem/brain.surf` exists.

The trimming step matters: the two surfaces differ in some places, especially at the base of the brain, and
those places shouldn't pull the fit. Trimming 10% instead of 0% moves the cortex by 2.1 mm (median) for 100307.

On 100307 the fit residual was 2.5 mm median (7.5 mm 95th percentile), and the sensors were 23–44 mm from the
scalp, none inside. The method was validated once against HCP's own transform. That transform is valid for a
FreeSurfer reconstruction of HCP's processed T1w; it was carried into the raw-T1w space with
`mri_robust_register`, which leaves the two brain surfaces within 1.3 mm (median). Compared with it, the
head-model transform moves cortical source points by 1.4 mm median (2.6 mm max) and MEG sensors by 2.2 mm
(4.0 mm). A functional test agreed: the evoked response to the most frequent StoryM trigger (code 88, 105
trials, peak around 210 ms), localized with dSPM using either transform, put transverse temporal cortex
(primary auditory) at or near the top of the regions in both hemispheres, with nearly the same region ranking.

Pitfalls:

- HCP's head model is a brain envelope. Compared with the watershed *inner skull* it looks about 5 mm off;
  compared with the watershed *brain* surface it matches. Always fit it to `brain.surf`.
- `check_coregistration.py`'s head-model comparison is the fit residual for this method, not an independent
  check, because the transform was fitted to that surface.

Fitted to a reconstruction of HCP's processed T1w instead of the raw one, it differed from HCP's transform by
about the same amount (cortex 1.5 mm median). Most of the difference is therefore in the fit itself, not in the
registration between the raw and processed images that the comparison above needs.

### `--method transform`

`transform.txt` holds HCP's coregistration as 4×4 matrices between four spaces:

| Name | Space |
|---|---|
| `bti` | 4D head frame, mm |
| `spm` | scanner RAS of HCP's processed `T1w_acpc_dc_restore.nii.gz`, mm |
| `vox07mm` | voxels of `T1w_acpc_dc_restore`, **1-based** (MATLAB) |
| `vox` | voxels of `<id>_MEG_anatomy_anatomical.nii`, HCP's 1 mm resampled anatomy, 1-based |

`bti2spm` gives head → MRI only if FreeSurfer was run on `T1w_acpc_dc_restore`. The chain is
`head → 4D head → spm (bti2spm) → surface RAS (from orig.mgz)`. It can't be combined with the raw T1w: the
processed image is AC-PC aligned and distortion corrected, which for 100307 is a rotation of about 11° and a
shift of about 44 mm. Bridging the two would need a registration to the processed image, so that image is
needed either way.

To use a different image named in the file, the general rule is:

```
head → 4D head  (inv(BTI_HEAD_TO_HEAD))
     → 1-based voxels of image X        (bti2<X-voxels>, e.g. bti2vox07mm)
     → 0-based voxels                   (subtract 1 from each index)
     → scanner RAS of image X           (image X's NIfTI affine)
     → FreeSurfer surface RAS           (orig.mgz of a recon-all run on image X)
```

For 100307, going through `bti2vox07mm`, the −1 shift and the NIfTI affine of `T1w_acpc_dc_restore` lands
within 0.001 mm of `bti2spm`, which confirms the rule. It has not been tried with the 1 mm `vox` image.

Notes on HCP transform files, from checking 57 subjects:

- all of them point to `T1w_acpc_dc_restore` and are internally consistent (`spm2bti == vox2bti @ spm2vox`);
- some have an extra `vox2bti_registered` matrix, which was identical to `vox2bti` in every case checked.

---

## 6. Known limitations

- Pnoise (noise with the participant present) is filed under `sub-emptyroom`, although it isn't an empty-room
  recording. Only Rnoise is linked as `AssociatedEmptyRoom`, for the noise covariance.
- `coordsystem.json` has empty `HeadCoilCoordinates` and `AnatomicalLandmarkCoordinates`, because HCP's public
  MEG data include no digitization. Its `HCPNote` field says so.
- The default transform is only as good as the hand-placed landmarks; check the pictures for every subject.
- The raw T1w has no gradient-distortion correction. This is part of the 1.4 mm difference between
  `--method headmodel` and HCP's transform.
- The `headmodel` ICP fit is rigid and uses one surface. A poor watershed `brain.surf` gives a poor fit, so
  check the pictures and the fit residual for every subject.
