# hcptobids: HCP MEG/MRI to BIDS

Converts unprocessed Human Connectome Project (HCP) data into a BIDS dataset ready for MEG source analysis:
StoryM task MEG with the head position restored, the noise recordings, the T1w/T2w MRI, and, from each
subject's own MRI, a FreeSurfer anatomy, head model, source space and MEG → MRI transform.

| Script | Purpose |
|---|---|
| `scripts/hcp2bids.py` | Raw task MEG (with head position), noise MEG, T1w/T2w → BIDS |
| `scripts/convert_empty_room_to_bids.py` | Convert only the noise recordings (same code as `hcp2bids.py`) |
| `scripts/run_freesurfer.py` | `recon-all` on the raw BIDS T1w |
| `scripts/make_head_model.py` | Watershed BEM, single-layer BEM + solution, ico-4 source space, fsaverage link |
| `scripts/create_transforms.py` | MEG head → MRI `trans.fif`, from landmarks placed by hand on the MRI |
| `scripts/check_coregistration.py` | Numeric checks and pictures of the MEG ↔ MRI alignment |
| `scripts/compare_fiducials.py` | Optional: how far hand-placed landmarks are from the positions HCP's head model implies (needs the head model file) |
| `scripts/common.py` | Shared constants (coordinate frames) and helpers |
| `eelbrain/pipeline.py` | Minimal eelbrain pipeline, to open the dataset in eelbrain's GUI |

Documentation:

- [docs/INSTALL.md](docs/INSTALL.md): Python environment and FreeSurfer
- [docs/TUTORIAL.md](docs/TUTORIAL.md): one subject end to end, with explanations
- [docs/COREGISTRATION_GUIDE.md](docs/COREGISTRATION_GUIDE.md): how the coregistration works, other methods,
  measured accuracy, known limitations
- [docs/MANUAL_COREGISTRATION.md](docs/MANUAL_COREGISTRATION.md): placing the three landmarks that define the
  transform, step by step

## Prerequisites

A Python environment from `environment.yml` or `requirements.txt`, and FreeSurfer 7 with a license. See
[docs/INSTALL.md](docs/INSTALL.md).

## Input data

From the HCP Young Adult release (<https://www.humanconnectome.org/study/hcp-young-adult>), for each subject:

- unprocessed MEG: the StoryM task runs and the noise recordings (Rnoise, Pnoise);
- unprocessed 3T structural MRI.

No processed HCP files are used. Each HCP package unpacks to `<id>/...`. Keep each kind in its own folder. The
folder names below are the ones used in the docs; the scripts take each folder as an argument, so any names
work.

```
$HCP_DIR/
├── MEG-StoryMath/<id>/unprocessed/MEG/{8,9}-StoryM/{4D,EPRIME}/
├── emptyroom/<id>/unprocessed/MEG/{1-Rnoise,2-Pnoise}/4D/
└── Structural/<id>/unprocessed/3T/{T1w_MPR1,T2w_SPC1}/
```

Why by hand: HCP removed the digitized head shape and fiducials from the public MEG data, so the MEG → MRI
transform can't be fitted from the raw data. The MEG head frame is defined by three landmarks (nasion and the
two ear points), so marking them on the subject's MRI gives the transform. See
[docs/COREGISTRATION_GUIDE.md](docs/COREGISTRATION_GUIDE.md) for the details, the accuracy and the
alternatives that use HCP's processed MEG anatomy files.

## Output layout

```
$BIDS_ROOT/
├── sub-<id>/
│   ├── anat/  sub-<id>_T1w.nii.gz, _T2w.nii.gz          raw scanner-space scans
│   └── meg/   sub-<id>_task-storymath_run-<N>_meg.fif + sidecars (head position, AssociatedEmptyRoom),
│              sub-<id>_coordsystem.json (landmark and head coil coordinates empty: HCP has no digitization)
├── sub-emptyroom/ses-<YYYYMMDD>/meg/  ..._task-noise_acq-{rnoise,pnoise}_run-<HHMM>_meg.fif   (date, start time UTC)
└── derivatives/
    ├── freesurfer/   SUBJECTS_DIR: sub-<id>/ (recon of the raw T1w in anat/), fsaverage
    │                 sub-<id>/bem/sub-<id>-{head,inner_skull-bem,inner_skull-bem-sol,ico-4-src}.fif
    └── mne/sub-<id>/meg/  sub-<id>_trans.fif (+ .json), <run>_coreg.png (alignment pictures)
```

The layout is the one eelbrain's pipeline reads, so the dataset can be opened with
[eelbrain/pipeline.py](eelbrain/pipeline.py).

## Workflow

Set these once:

```bash
export HCP_DIR=/path/to/hcp-data              # holds MEG-StoryMath/, emptyroom/, Structural/
export BIDS_ROOT=$HCP_DIR/hcp-bids            # output
export FREESURFER_HOME=/path/to/freesurfer    # contains SetUpFreeSurfer.sh
cd /path/to/hcptobids
```

Each step takes `--subjects 100307 ...`. Without it, each step processes every subject that is ready for it.
The order matters: FreeSurfer reads the T1w from step 1, and the landmarks are placed on the scalp from step 3.

**1. Raw data to BIDS** (minutes per subject)

```bash
python scripts/hcp2bids.py $HCP_DIR/MEG-StoryMath $HCP_DIR/Structural $BIDS_ROOT --noise-root $HCP_DIR/emptyroom --subjects 100307
```

**2. FreeSurfer** (about 30 min per subject with 8 threads; `--n-jobs` subjects at once, `--n-threads` each)

```bash
python scripts/run_freesurfer.py $BIDS_ROOT --subjects 100307 --n-threads 8
tail -f $BIDS_ROOT/derivatives/freesurfer/sub-100307/scripts/recon-all-status.log   # progress
```

**3. Head model** (after recon-all has finished; also makes the scalp surface used in step 4)

```bash
python scripts/make_head_model.py $BIDS_ROOT --subjects 100307
```

**4. MEG → MRI transform** (a few minutes per subject, by hand)

Place the nasion and both ear points on the MRI and click **Save MRI Fid.** in eelbrain's coregistration window
(or `mne coreg`), as in [docs/MANUAL_COREGISTRATION.md](docs/MANUAL_COREGISTRATION.md). Then:

```bash
python scripts/create_transforms.py $BIDS_ROOT --subjects 100307
```

The default, `--method fiducials`, builds the transform from the saved landmarks. A subject without saved
landmarks fails. If you have HCP's MEG anatomy package, `--method headmodel --anatomy-root
$HCP_DIR/MEG-anatomy` fits HCP's head model instead; see the guide for the methods and their measured accuracy.

**5. Check the alignment**

```bash
python scripts/check_coregistration.py $BIDS_ROOT --subjects 100307
```

What to expect:
- **no sensors inside the scalp**, with the nearest sensors a few centimetres away;
- `derivatives/mne/sub-<id>/meg/*_coreg.png`: head upright and centred in the helmet, sensors all around it.

**Optional: how far off are the landmarks?** This needs the subject's HCP head model
(`MEG-anatomy/<id>/MEG/anatomy/<id>_MEG_anatomy_headmodel.mat`, from the MEG anatomy package). Steps 1–5 don't:
without it, the transform is made and checked the same way, but its accuracy can't be measured.

```bash
python scripts/compare_fiducials.py $BIDS_ROOT --anatomy-root $HCP_DIR/MEG-anatomy --subjects 100307
```

It prints how far each landmark is from where HCP's head model says it should be (forward, left, up, in mm),
and the resulting cortex error. `check_coregistration.py --anatomy-root $HCP_DIR/MEG-anatomy` adds a
head-model line to the alignment check as well.

## Using the result in MNE

```python
import os, mne
from mne_bids import BIDSPath, read_raw_bids

bids_root = os.environ["BIDS_ROOT"]
subjects_dir = f"{bids_root}/derivatives/freesurfer"
subject = "sub-100307"

raw = read_raw_bids(BIDSPath(subject="100307", task="storymath", run=8, datatype="meg", root=bids_root))
trans = mne.read_trans(f"{bids_root}/derivatives/mne/{subject}/meg/{subject}_trans.fif")
src = mne.read_source_spaces(f"{subjects_dir}/{subject}/bem/{subject}-ico-4-src.fif")
bem = mne.read_bem_solution(f"{subjects_dir}/{subject}/bem/{subject}-inner_skull-bem-sol.fif")
fwd = mne.make_forward_solution(raw.info, trans=trans, src=src, bem=bem, eeg=False)
```

## Verification

Check the dataset with the BIDS Validator, either in a browser at
<https://bids-standard.github.io/bids-validator/> or, with [Deno](https://deno.com) installed:

```bash
deno run -ERWN jsr:@bids/validator $BIDS_ROOT
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Activate the Python environment from [docs/INSTALL.md](docs/INSTALL.md) |
| `KeyError: 'HCP_DIR'` in Python | Python was started from a terminal without the variables. Export them and restart Python |
| `FreeSurfer not found` | Set `FREESURFER_HOME` or pass `--freesurfer-home` |
| `No Rnoise/Pnoise 4D data found` | `--noise-root` must point at the `emptyroom/` folder with `unprocessed/MEG` inside each subject, not the QC `datacheck` package |
| `No hand-placed fiducials` | Place the landmarks and click **Save MRI Fid.** ([docs/MANUAL_COREGISTRATION.md](docs/MANUAL_COREGISTRATION.md)) |
| `..._MEG_anatomy_headmodel.mat` not found (`--method headmodel`) | Put the subject's head model file in `MEG-anatomy/<id>/MEG/anatomy/` |
| `No FreeSurfer orig.mgz` | Run step 2 first, or check `recon-all.log` in the subject's `scripts/` folder |
| `No watershed brain surface` | Run step 3 before step 4 |
| FreeSurfer license error | Put `license.txt` in `$FREESURFER_HOME`, or set `FS_LICENSE` to its path |
| Sensors inside the scalp, or a tilted head | Check the landmarks in the coregistration window; look at the watershed surfaces in Freeview ([docs/INSTALL.md](docs/INSTALL.md#using-freesurfer)), the watershed may have failed |
