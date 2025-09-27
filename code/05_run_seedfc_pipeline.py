#!/usr/bin/env python3
"""

Implements seed-to-voxel (pain-matrix) analyses inspired by:
Pando-Naude et al., Sci Rep 2019 (PMC6820536).
- creates 5mm spheres around Supplementary Table 1 coordinates (34 seeds)
- extracts cleaned seed time-series and whole-brain voxel time-series from fMRIPrep outputs
- computes seed-to-voxel r maps (Fisher z), saves per subject/condition
- baseline FM vs HC group t-test (FDR correction) -> select seeds
- Mpre vs Mpos paired tests for selected seeds (within-group)
- correlation of ΔPI with ΔrsFC for FM group
"""
import os, glob
import numpy as np
import pandas as pd
import nibabel as nib
from nilearn.input_data import NiftiSpheresMasker, NiftiMasker
from nilearn.datasets import fetch_icbm152_2009
from nilearn import image, plotting
from nilearn.signal import clean
from scipy.stats import ttest_ind, ttest_rel, pearsonr, ttest_1samp
from statsmodels.stats.multitest import fdrcorrection
import matplotlib.pyplot as plt

# ----------------------
# USER EDIT: paths
# ----------------------
PROJECT_DIR = '/Users/anushaacharya/Projects/New_project/my-fmri-project'
PREPROC_DIR = f"{PROJECT_DIR}/derivatives/fmriprep"   # path to fmriprep outputs root (derivatives/fmriprep)
DATA_DIR = f"{PROJECT_DIR}/data/ds001928"          # path to BIDS dataset root (if you need behavioral files)
OUT_DIR = "./seedfc_results"
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------
# PARAMETERS (paper settings)
# ----------------------
SPHERE_RADIUS_MM = 5
LOW_PASS = 0.09
HIGH_PASS = 0.008

# ----------------------
# Seed coordinates from Supplementary Table 1 (MNI). 
# Each bilateral region yields two seeds (R then L). Labels chosen for convenience.
# Source: Supplementary Table 1, Pando-Naude et al. 2019. (MNI x y z)
# ----------------------
seed_coords = [
    ("ACC_R",  (1,  8, 30)), ("ACC_L",  (-2,  8, 30)),
    ("AMYG_R", (26,  0,-22)), ("AMYG_L", (-24, -2,-22)),
    ("AnG_R",  (54,-57, 33)), ("AnG_L",  (33,-48,-60)),
    ("BA41_R", (50,-21,  7)), ("BA41_L", (-52,-19,  7)),
    ("CAU_R",  (14,  4, 20)), ("CAU_L",  (-12, 14,  8)),
    ("GP_R",   (18, -2, -4)), ("GP_L",   (-12,  0,  2)),
    ("INS_R",  (36,  6,  6)), ("INS_L",  (-48, 12, -2)),
    ("M1_R",   (10,-30, 70)), ("M1_L",   (-10,-26, 68)),
    ("mPFC_R", (2, 46,-16)), ("mPFC_L", (-2, 46,-16)),
    ("PAG_R",  (6,-32,-10)), ("PAG_L",  (-6,-32,-10)),
    ("PCC_R",  (12,-56,  6)), ("PCC_L",  (-12,-56,  6)),
    ("PUT_R",  (28,  6, -2)), ("PUT_L",  (-22,  8, -4)),
    ("SI_R",   (52,-16, 44)), ("SI_L",   (-48,-24, 52)),
    ("SII_R",  (52,-20, 16)), ("SII_L",  (-58,-24, 14)),
    ("SMA_R",  (12,  2, 68)), ("SMA_L",  (-12,  2, 68)),
    ("STS_R",  (60,-46, -4)), ("STS_L",  (-60,-48, -4)),
    ("THA_R",  (20,-18, 12)), ("THA_L",  (-10,-22,  6))
]

# ----------------------
# Utilities: locate fmriprep preproc files & confounds, and simple subject grouping.
# We assume subjects are in PREPROC_DIR/sub-*/func/
# ----------------------
def list_subjects(preproc_dir):
    subs = sorted([d for d in os.listdir(preproc_dir) if d.startswith("sub-")])
    return subs

def find_func_and_confounds(preproc_dir, sub):
    """Return a list of tuples (func_file, confounds_tsv) for that subject; sorts by filename."""
    func_dir = os.path.join(preproc_dir, sub, "func")
    if not os.path.isdir(func_dir):
        return []
    funcs = sorted(glob.glob(os.path.join(func_dir, "*desc-preproc_bold.nii*")))
    result = []
    for f in funcs:
        base = os.path.basename(f)
        # confounds file pattern that fmriprep produces
        conf = f.replace("desc-preproc_bold.nii.gz", "desc-confounds_regressors.tsv")
        if not os.path.exists(conf):
            conf = f.replace("_bold.nii.gz", "_confounds.tsv")  # older naming
        if not os.path.exists(conf):
            conf = None
        result.append((f, conf))
    return result

# ----------------------
# confound loader: choose motion + first N aCompCor components
# ----------------------
def load_confounds(confounds_tsv, n_acompcor=5):
    if confounds_tsv is None:
        return None
    df = pd.read_csv(confounds_tsv, sep="\t")
    # common motion column names in fmriprep
    motion_cols = [c for c in df.columns if c.lower() in (
        "trans_x","trans_y","trans_z","rot_x","rot_y","rot_z", "rot_x_mm", "rot_y_mm", "rot_z_mm")]
    # fallback: look for 'trans_x' in columns ignoring case
    if not motion_cols:
        motion_cols = [c for c in df.columns if 'trans' in c.lower() or 'rot' in c.lower()]
    acomp = [c for c in df.columns if c.startswith("a_comp_cor")]
    acomp = sorted(acomp)[:n_acompcor]
    take = list(motion_cols) + acomp
    if len(take)==0:
        return None
    X = df[take].fillna(0).values
    return X

# ----------------------
# compute TR (time resolution) by reading nifti header
# ----------------------
def get_tr(nifti_file):
    img = nib.load(nifti_file)
    zooms = img.header.get_zooms()
    if len(zooms) >= 4:
        return float(zooms[3])
    # fallback: try to read from JSON sidecar (fmriprep has *_bold.json)
    json_file = nifti_file.replace(".nii.gz", ".json")
    if os.path.exists(json_file):
        j = pd.read_json(json_file, typ="series")
        if 'RepetitionTime' in j:
            return float(j['RepetitionTime'])
    raise RuntimeError("Could not detect TR for %s" % nifti_file)

# ----------------------
# Prepare global brain mask (ICBM template mask)
# ----------------------
icbm = fetch_icbm152_2009()
mni_mask_img = image.load_img(icbm['mask'])
# We'll use a common mask for all subjects so maps are directly comparable

# ----------------------
# Step A: for each subject & run, extract:
#   - seed time-series (per seed)
#   - whole-brain voxel time-series (masker)
#   - compute seed-to-voxel correlation maps (Fisher z) and save to OUT_DIR
# ----------------------
masker = NiftiMasker(mask_img=mni_mask_img, standardize=False)  # we'll clean manually

subjects = list_subjects(PREPROC_DIR)
print("Found subjects:", subjects)

# keep a registry: subject -> list of dicts with fields: func, confounds, label (we'll heuristically label runs later)
registry = {}
for sub in subjects:
    items = find_func_and_confounds(PREPROC_DIR, sub)
    registry[sub] = []
    for func, conf in items:
        # label = run name (filename)
        label = os.path.basename(func)
        registry[sub].append(dict(func=func, confounds=conf, label=label))

# --- helper to clean & extract ---
def extract_seed_and_voxel_timeseries(func_file, confounds_file, seed_coords, tr):
    # 1) build masker for seeds
    seeds_coords_list = [c for (_, c) in seed_coords]
    spheres_masker = NiftiSpheresMasker(seeds_coords_list, radius=SPHERE_RADIUS_MM,
                                       allow_overlap=True, detrend=False,
                                       standardize=False, memory="nilearn_cache")
    # 2) extract raw seed timeseries
    seed_ts = spheres_masker.fit_transform(func_file)   # shape: (n_timepoints, n_seeds)
    # 3) extract voxel timeseries from whole brain mask
    brain_ts = masker.fit_transform(func_file)          # (n_timepoints, n_voxels)
    # 4) load confounds and clean both time-series (regress confounds + bandpass)
    confs = load_confounds(confounds_file) if confounds_file else None
    seed_ts_clean = clean(seed_ts, sessions=None, detrend=True, standardize=True,
                          low_pass=LOW_PASS, high_pass=HIGH_PASS, t_r=tr, confounds=confs)
    brain_ts_clean = clean(brain_ts, sessions=None, detrend=True, standardize=True,
                           low_pass=LOW_PASS, high_pass=HIGH_PASS, t_r=tr, confounds=confs)
    return seed_ts_clean, brain_ts_clean

# store per-subject per-run fisher z maps for each seed in memory index (and save images)
zmaps_registry = {}   # {sub: [{label, func, conf, tr, seed_maps (n_seeds x n_voxels)}...]}

for sub, runs in registry.items():
    zmaps_registry[sub] = []
    for run in runs:
        func = run['func']
        conf = run['confounds']
        try:
            tr = get_tr(func)
        except Exception as e:
            print("WARNING: unable to read TR for", func, "-> skipping. Err:", e)
            continue
        print(f"Processing {sub} {os.path.basename(func)} (TR={tr}) ...")
        seed_ts, voxel_ts = extract_seed_and_voxel_timeseries(func, conf, seed_coords, tr)
        # compute correlation seed <-> every voxel:
        # seed_ts: (T, n_seeds), voxel_ts: (T, n_voxels)
        # compute correlation per seed as dot product of z-scored time series
        # but both are already standardized by clean() so we can compute dot/T
        T = seed_ts.shape[0]
        # sanity zscore
        seed_ts_z = (seed_ts - seed_ts.mean(0)) / (seed_ts.std(0) + 1e-12)
        voxel_ts_z = (voxel_ts - voxel_ts.mean(0)) / (voxel_ts.std(0) + 1e-12)
        corr = (seed_ts_z.T @ voxel_ts_z) / (T - 1)  # shape (n_seeds, n_voxels)
        # Fisher z
        corr = np.clip(corr, -0.9999, 0.9999)
        zcorr = np.arctanh(corr)  # fisher z
        # save per-seed NIfTI images
        for i, (label, coord) in enumerate(seed_coords):
            vec = zcorr[i, :]
            img = masker.inverse_transform(vec)   # create nifti in MNI space
            outimg = os.path.join(OUT_DIR, f"{sub}__{os.path.basename(func).replace('.nii.gz','')}__{label}__zmap.nii.gz")
            img.to_filename(outimg)
        # save in registry memory for later group stats
        zmaps_registry[sub].append(dict(func=func, conf=conf, label=run['label'], tr=tr, zcorr=zcorr))
    print("done", sub)

# ----------------------
# Step 2: Baseline contrast (paper used Cpre and Mpre as baseline)
# We'll create a baseline map per subject by averaging the two *pre* runs.
# Heuristic: we try to identify run order by filename order (your filenames might contain run-/task-/acq- info).
# If your dataset labels runs differently, create a small CSV mapping runs -> conditions and edit here.
# ----------------------
# Heuristic mapping: assume the two earliest runs (alphabetical) are pre runs (Mpre and Cpre).
# Better: if you have a mapping CSV, load it here and use that instead.
# ----------------------
mapping_csv = os.path.join(DATA_DIR, "run_condition_map.csv")
# OPTIONAL: load mapping if present (columns: subject, label, condition) where condition in [Cpre,Cpos,Mpre,Mpos]
runmap = {}
if os.path.exists(mapping_csv):
    dfmap = pd.read_csv(mapping_csv)
    for _, r in dfmap.iterrows():
        runmap.setdefault(r.subject, {})[r.label] = r.condition

baseline_maps_by_seed = {}  # seed_idx -> list of baseline maps (one per subject)
for s_i, (lab, coord) in enumerate(seed_coords):
    baseline_maps_by_seed[s_i] = []

subj_list = []
for sub in zmaps_registry:
    subj_list.append(sub)
    # pick two runs to be baseline; if mapping provided, use labels Cpre/Mpre; else use first two processed runs
    runs = zmaps_registry[sub]
    if not runs:
        continue
    if sub in runmap:
        # build baseline from runs labeled 'Cpre' and 'Mpre'
        basel_runs = [r for r in runs if runmap[sub].get(r['label']) in ("Cpre","Mpre")]
    else:
        basel_runs = runs[:2]
    if len(basel_runs) < 1:
        continue
    # average their zcorrs (per seed)
    # ensure they have same seed ordering
    avg = np.mean([r['zcorr'] for r in basel_runs], axis=0)
    # append per seed
    for s_i in baseline_maps_by_seed:
        baseline_maps_by_seed[s_i].append(avg[s_i,:])

# Convert to numpy arrays (n_subjects x n_voxels) per seed
for s_i in list(baseline_maps_by_seed.keys()):
    baseline_maps_by_seed[s_i] = np.array(baseline_maps_by_seed[s_i])  # shape (n_subj, n_voxels)

# ----------------------
# Need group labels: which subject is FM vs HC?
# Paper has group assignment. For this dataset (ds001928) check participants.tsv or participants.json
# Heuristic: try to read participants.tsv from dataset root and look for 'group' column.
# ----------------------
participants_tsv = os.path.join(DATA_DIR, "participants.tsv")
group_by_sub = {}
if os.path.exists(participants_tsv):
    p = pd.read_csv(participants_tsv, sep="\t")
    for _, row in p.iterrows():
        sid = f"sub-{row['participant_id']}" if not str(row['participant_id']).startswith("sub-") else str(row['participant_id'])
        group_by_sub[sid] = row.get("group", row.get("diagnosis", "unknown"))
else:
    # fallback: user must supply groups manually
    print("WARNING: participants.tsv not found in DATA_DIR. Please provide group mapping in participants.tsv or edit group_by_sub manually.")
    # assume first half FM, second half HC (NOT ideal)
    mid = len(subj_list)//2
    for i, s in enumerate(subj_list):
        group_by_sub[s] = "FM" if i < mid else "HC"

# build index per group in same order as baseline_maps_by_seed entries
subj_order = subj_list
group_labels = [group_by_sub.get(s, "unknown") for s in subj_order]
print("Subject order and groups:", list(zip(subj_order, group_labels)))

# ----------------------
# Per-seed baseline two-sample t-test (FM vs HC) across voxels
# mark seeds with any significant voxel after FDR (q=0.05)
# ----------------------
alpha = 0.05
selected_seeds = []
for s_i, arr in baseline_maps_by_seed.items():
    # arr shape (n_subj, n_voxels) but we must reorder to match subj_order
    # arr currently appended in zmaps order; we assumed subject_list order earlier - check lengths
    if arr.shape[0] != len(subj_order):
        print("WARNING: mismatch subj count for seed", s_i, "arr.shape", arr.shape)
    # split by group
    FM_idx = [i for i,s in enumerate(subj_order) if group_by_sub.get(s) == "FM"]
    HC_idx = [i for i,s in enumerate(subj_order) if group_by_sub.get(s) == "HC"]
    if len(FM_idx) < 2 or len(HC_idx) < 2:
        continue
    FM_data = arr[FM_idx,:]
    HC_data = arr[HC_idx,:]
    tvals, pvals = ttest_ind(FM_data, HC_data, axis=0, equal_var=False)
    # FDR correction
    reject, p_fdr = fdrcorrection(pvals, alpha=alpha)
    if reject.any():
        selected_seeds.append((s_i, seed_coords[s_i][0]))
        # save a thresholded map of baseline difference (tvals), for visualization:
        t_map = np.copy(tvals)
        t_map[~reject] = 0
        img = masker.inverse_transform(t_map)
        img.to_filename(os.path.join(OUT_DIR, f"baseline_seed_{seed_coords[s_i][0]}__tmap_thresh_fdr.nii.gz"))

print("Selected seeds at baseline (indices,label):", selected_seeds)

# ----------------------
# Step 3: Mpre vs Mpos paired tests for selected seeds (within each group)
# We'll take for each subject the Mpre and Mpos runs (if mapping provided), else assume ordering:
#   For each subject: find runs labeled Mpre and Mpos (or pick runs 1&2 vs 3&4 by file order).
# Compute per-subject delta = Mpre - Mpos (or pre - post).
# Then run one-sample t-test across FM subjects (H0: mean delta = 0).
# ----------------------
def collect_condition_maps(sub_zmaps, cond_label):
    """Given zmaps entries for subject, return the zcorr array for run whose label contains cond_label (heuristic)."""
    # try exact label match
    for r in sub_zmaps:
        if cond_label in r['label']:
            return r['zcorr']
    # fallback: if cond_label is 'Mpre' or 'Mpos' and labels contain 'run-1' etc, we assume order:
    return None

# Build dict subject->map for Mpre and Mpos using runmap if provided, else heuristics
mpre_maps = {}
mpos_maps = {}
for sub in zmaps_registry:
    runs = zmaps_registry[sub]
    # try mapping file
    if os.path.exists(mapping_csv) and sub in runmap:
        # find run with label mapping to Mpre
        mpre = None; mpos = None
        for r in runs:
            lab = r['label']
            cond = runmap[sub].get(lab)
            if cond == "Mpre": mpre = r['zcorr']
            if cond == "Mpos": mpos = r['zcorr']
    else:
        # Heuristic: if 4 runs, assume order [rs1, rs2, rs3, rs4] where rs1 pre, rs2 pre/post depends on ordering.
        # Here we try to assign Mpre/Mpos by presence of 'run-1','run-2' strings - user may need to edit mapping_csv.
        if len(runs) >= 4:
            mpre = runs[0]['zcorr']
            mpos = runs[2]['zcorr']
        elif len(runs) >= 2:
            mpre = runs[0]['zcorr']
            mpos = runs[1]['zcorr']
        else:
            mpre = None; mpos = None
    if mpre is not None and mpos is not None:
        mpre_maps[sub] = mpre
        mpos_maps[sub] = mpos

# Now compute differences (Mpre - Mpos) per subject for selected seeds
for (s_i, label) in selected_seeds:
    # collect FM group diffs and HC group diffs, per voxel
    FM_diffs = []
    HC_diffs = []
    for sub in sorted(mpre_maps.keys()):
        if sub not in mpos_maps:
            continue
        diff = mpre_maps[sub][s_i,:] - mpos_maps[sub][s_i,:]  # shape n_voxels
        if group_by_sub.get(sub) == "FM":
            FM_diffs.append(diff)
        elif group_by_sub.get(sub) == "HC":
            HC_diffs.append(diff)
    if len(FM_diffs) >= 2:
        FM_diffs = np.array(FM_diffs)
        tvals, pvals = ttest_1samp(FM_diffs, 0, axis=0)
        reject, p_fdr = fdrcorrection(pvals, alpha=alpha)
        t_map = np.copy(tvals); t_map[~reject] = 0
        outname = os.path.join(OUT_DIR, f"{label}__Mpre_vs_Mpos__FM_tmap_fdr.nii.gz")
        masker.inverse_transform(t_map).to_filename(outname)
    if len(HC_diffs) >= 2:
        HC_diffs = np.array(HC_diffs)
        tvals, pvals = ttest_1samp(HC_diffs, 0, axis=0)
        reject, p_fdr = fdrcorrection(pvals, alpha=alpha)
        t_map = np.copy(tvals); t_map[~reject] = 0
        outname = os.path.join(OUT_DIR, f"{label}__Mpre_vs_Mpos__HC_tmap_fdr.nii.gz")
        masker.inverse_transform(t_map).to_filename(outname)

print("Step 3 complete. Result t-maps saved to:", OUT_DIR)

# ----------------------
# Step 4: Correlate ΔPI with Δrs-FC for FM subjects
# We need per-subject ΔPI (pain intensity change: pre - post for music)
# Look for a behavioural file (participants.tsv or a separate CSV). If not found, user should supply a small CSV
# Format expected: delta_pain_df.csv with columns: subject, delta_PI, delta_PU   (or participants.tsv with those columns)
# ----------------------
pain_csv = os.path.join(DATA_DIR, "delta_pain_scores.csv")
delta_PI = {}
if os.path.exists(pain_csv):
    p = pd.read_csv(pain_csv)
    for _, r in p.iterrows():
        sb = r['subject'] if str(r['subject']).startswith("sub-") else f"sub-{r['subject']}"
        delta_PI[sb] = r['delta_PI']
else:
    # try participants.tsv
    if os.path.exists(participants_tsv):
        p = pd.read_csv(participants_tsv, sep="\t")
        for _, r in p.iterrows():
            sb = f"sub-{r['participant_id']}" if not str(r['participant_id']).startswith("sub-") else str(r['participant_id'])
            if 'delta_PI' in r:
                delta_PI[sb] = r['delta_PI']

# Example: correlate ΔPI with mean Δrs-FC in the right precuneus cluster (or whole brain peak).
# We'll compute per-subject mean Δrs-FC within the cluster saved earlier (if exists for one selected seed).
# For simplicity pick the first selected seed and its FM tmap cluster as the ROI for correlation.
if selected_seeds:
    seed_idx, seed_label = selected_seeds[0]
    # load the FM tmap created above (if any)
    candidate_roi = glob.glob(os.path.join(OUT_DIR, f"{seed_label}__Mpre_vs_Mpos__FM_tmap_fdr.nii.gz"))
    if candidate_roi:
        roi_img = image.load_img(candidate_roi[0])
        # extract mean delta rsfc (Mpre - Mpos) inside ROI for each FM subject
        vals = []
        pis = []
        for sub in sorted(mpre_maps.keys()):
            if group_by_sub.get(sub) != "FM": 
                continue
            if sub not in delta_PI:
                continue
            diff = mpre_maps[sub][seed_idx,:] - mpos_maps[sub][seed_idx,:]
            # mean inside ROI
            mean_val = masker.inverse_transform(diff)  # gives image; compute mean inside roi
            # sample values:
            arr = mean_val.get_fdata().ravel()
            roi_mask = roi_img.get_fdata().ravel() != 0
            if roi_mask.sum() == 0:
                continue
            vals.append(arr[roi_mask].mean())
            pis.append(delta_PI[sub])
        if len(vals) >= 3:
            r, p = pearsonr(vals, pis)
            print(f"Correlation ΔPI vs ΔrsFC (seed {seed_label}): r={r:.3f}, p={p:.3f}")
        else:
            print("Not enough overlapping FM subjects with ΔPI to compute correlation (need >=3).")
    else:
        print("No FM thresholded tmap found for seed", seed_label, " — generate or pick an ROI manually.")
else:
    print("No selected seeds: cannot compute ΔPI correlation.")

print("All done. Results in", OUT_DIR)
