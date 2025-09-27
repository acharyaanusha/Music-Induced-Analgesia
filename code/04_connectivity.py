#!/usr/bin/env python3

import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
import seaborn as sns

from nilearn import image, datasets
from nilearn.input_data import NiftiLabelsMasker
from nilearn.signal import clean

def find_fmriprep_files(project_dir, subject, task):
    func_dir = os.path.join(project_dir, "derivatives", "fmriprep", f"sub-{subject}", "func")
    if not os.path.isdir(func_dir):
        raise FileNotFoundError(f"fMRIPrep func dir not found: {func_dir}")

    # pattern: *task-{task}*_space-*desc-preproc_bold.nii.gz
    bold_pattern = os.path.join(func_dir, f"*task-{task}*_space-*desc-preproc_bold.nii.gz")
    bold_files = glob.glob(bold_pattern)
    if not bold_files:
        # try match without "task-" if user passed task name differently
        alt_pattern = os.path.join(func_dir, f"*{task}*_space-*desc-preproc_bold.nii.gz")
        bold_files = glob.glob(alt_pattern)
    if not bold_files:
        raise FileNotFoundError(f"No preproc BOLD found for sub-{subject} task={task} in {func_dir}.\nSearched: {bold_pattern}")

    bold_file = sorted(bold_files)[0]  # choose first match

    # confounds file pattern
    conf_pattern = os.path.join(func_dir, f"*task-{task}*_desc-confounds_timeseries.tsv")
    conf_files = glob.glob(conf_pattern)
    if not conf_files:
        # fallback
        conf_files = glob.glob(os.path.join(func_dir, f"*{task}*_desc-confounds_timeseries.tsv"))
    if not conf_files:
        raise FileNotFoundError(f"No confounds TSV found for sub-{subject} task={task} in {func_dir}")

    conf_file = sorted(conf_files)[0]

    # brain mask (use preproc brain mask if available)
    mask_pattern = os.path.join(func_dir, f"*task-{task}*_space-*desc-brain_mask.nii.gz")
    mask_files = glob.glob(mask_pattern)
    if not mask_files:
        mask_files = glob.glob(os.path.join(func_dir, f"*{task}*_space-*desc-brain_mask.nii.gz"))
    mask_file = sorted(mask_files)[0] if mask_files else None

    return bold_file, conf_file, mask_file

def choose_confounds(confounds_df):
    """
    Choose a sensible set of confounds.
    We'll attempt to use:
      - motion params: trans_x trans_y trans_z rot_x rot_y rot_z
      - framewise_displacement (FD) (optionally)
      - a_comp_cor components (a_comp_cor_00 ... a_comp_cor_99) if present (take up to 6)
    Returns dataframe with chosen columns (and fills NaNs).
    """
    motions = ['trans_x','trans_y','trans_z','rot_x','rot_y','rot_z']
    chosen = []
    for col in motions:
        if col in confounds_df.columns:
            chosen.append(col)

    # Add aCompCor components if present
    ac_cols = [c for c in confounds_df.columns if c.startswith('a_comp_cor')]
    ac_cols_sorted = sorted(ac_cols)[:6]  # up to first 6 components
    chosen += ac_cols_sorted

    # add framewise displacement (optional, helpful for scrubbing if you want)
    if 'framewise_displacement' in confounds_df.columns:
        chosen.append('framewise_displacement')

    # fallback: if nothing found, try 'global_signal' or 'white_matter' 'csf'
    fallback = []
    for alt in ['global_signal', 'white_matter', 'csf']:
        if alt in confounds_df.columns:
            fallback.append(alt)
    chosen += fallback

    # filter to existing columns, and remove duplicates
    chosen = [c for i,c in enumerate(chosen) if c in confounds_df.columns and c not in chosen[:i]]

    conf_df = confounds_df[chosen].copy()
    # fill NaNs (forward fill then backfill; if still NaN, set zeros)
    conf_df = conf_df.fillna(method='ffill').fillna(method='bfill').fillna(0.0)
    return conf_df

def fetch_atlas(name):
    """
    Return atlas img and labels for a few named atlases.
    Supports: schaefer200, schaefer400, aal, desikan
    Defaults to schaefer200.
    """
    name = name.lower()
    if name.startswith('schaefer'):
        # parse number
        if name == 'schaefer200':
            n_rois = 200
        elif name == 'schaefer400':
            n_rois = 400
        else:
            # default
            n_rois = 200
        print(f"Downloading Schaefer atlas ({n_rois} parcels, 7 networks) via nilearn...")
        atlas = datasets.fetch_atlas_schaefer_2018(n_rois=n_rois, yeo_networks=7, verbose=1)
        labels_img = atlas['maps']
        labels = [f"ROI_{i}" for i in range(1, n_rois+1)]
        return labels_img, labels
    elif name == 'aal':
        atlas = datasets.fetch_atlas_aal()
        labels_img = atlas['maps']
        labels = atlas['labels']
        return labels_img, labels
    elif name == 'desikan':
        atlas = datasets.fetch_atlas_surf_destrieux()  # fallback, may be different
        # Note: if atlas not suitable, raise
        raise NotImplementedError("desikan handler not fully implemented; use schaefer or aal.")
    else:
        raise ValueError("Unsupported atlas. Use schaefer200, schaefer400, or aal.")

def compute_connectivity(timeseries, method='pearson'):
    # timeseries: array (n_timepoints, n_rois)
    if method == 'pearson':
        # correlation across time: produce (n_rois x n_rois)
        corr = np.corrcoef(timeseries.T)
        # clip to [-1,1] numerical stability
        corr = np.clip(corr, -1.0, 1.0)
        return corr
    else:
        raise ValueError("Only 'pearson' currently implemented")

def main(args):
    project_dir = os.path.abspath(args.project_dir)
    subject = args.subject
    task = args.task
    atlas_name = args.atlas
    outdir = os.path.abspath(args.outdir) if args.outdir else os.path.join(project_dir, "derivatives", "connectivity")
    os.makedirs(outdir, exist_ok=True)

    print("Looking for fMRIPrep outputs...")
    bold_file, conf_file, mask_file = find_fmriprep_files(project_dir, subject, task)
    print(" BOLD:", bold_file)
    print(" Confounds:", conf_file)
    print(" Mask:", mask_file if mask_file else "not found (will compute)")

    # load confounds
    confounds_df = pd.read_csv(conf_file, sep='\t')
    confounds_for_regression = choose_confounds(confounds_df)
    print("Using confounds:", list(confounds_for_regression.columns))

    # Load BOLD image and get TR
    img = nib.load(bold_file)
    header = img.header
    zooms = header.get_zooms()
    if len(zooms) < 4 or zooms[-1] == 0:
        # fallback: ask user to provide TR (here we'll assume 1.0s if missing)
        tr = args.tr if args.tr else 1.0
        print(f"Could not read TR from header; using TR={tr} s (you can pass --tr).")
    else:
        tr = zooms[-1]
        print(f"Detected TR = {tr:.3f} s from NIfTI header")

    # fetch atlas
    labels_img, labels = fetch_atlas(atlas_name)

    # decide masker: use fMRIPrep brain mask if present else compute an EPI mask
    if mask_file:
        mask_img = mask_file
    else:
        print("Computing mask from first volume (nilearn compute_epi_mask)...")
        from nilearn.masking import compute_epi_mask
        mask_img = compute_epi_mask(bold_file)

    # create NiftiLabelsMasker (extract parcel time series)
    masker = NiftiLabelsMasker(labels_img, standardize=False, detrend=False, low_pass=None, high_pass=None,
                               t_r=tr, memory='nilearn_cache', verbose=1)

    # First extract raw timeseries (no cleaning) so we can inspect shape
    print("Extracting raw label timeseries (no cleaning yet)...")
    raw_ts = masker.fit_transform(bold_file, confounds=None)
    print(" raw_ts shape (timepoints x regions):", raw_ts.shape)

    # Now clean: use nilearn.signal.clean which accepts confounds and filtering
    # But NiftiLabelsMasker.transform accepts 'confounds' and applies internal cleaning reliably.
    # We'll call masker.transform with confounds and with filtering params.
    print("Running cleaning: detrending, bandpass filtering (0.01-0.1 Hz), regressing confounds...")
    # Set filter params (rest defaults). You can change these via args if you want.
    low_pass = 0.1
    high_pass = 0.01

    # transform with confounds: masker will apply temporal filtering when low_pass/high_pass set above
    masker = NiftiLabelsMasker(labels_img, standardize=True, detrend=True,
                               low_pass=low_pass, high_pass=high_pass, t_r=tr,
                               memory='nilearn_cache', verbose=1)

    cleaned_ts = masker.fit_transform(bold_file, confounds=confounds_for_regression.values)
    # cleaned_ts shape: (n_timepoints, n_regions)
    print(" cleaned_ts shape:", cleaned_ts.shape)

    # Save timeseries per ROI
    ts_df = pd.DataFrame(cleaned_ts, columns=labels)
    ts_out_csv = os.path.join(outdir, f"sub-{subject}_task-{task}_{atlas_name}_timeseries.csv")
    ts_df.to_csv(ts_out_csv, index=False)
    print("Saved timeseries ->", ts_out_csv)

    # Compute connectivity (Pearson r)
    conn = compute_connectivity(cleaned_ts, method='pearson')
    conn_out_npy = os.path.join(outdir, f"sub-{subject}_task-{task}_{atlas_name}_conn.npy")
    np.save(conn_out_npy, conn)
    conn_out_csv = os.path.join(outdir, f"sub-{subject}_task-{task}_{atlas_name}_conn.csv")
    pd.DataFrame(conn, index=labels, columns=labels).to_csv(conn_out_csv)
    print("Saved connectivity ->", conn_out_csv)

    # Fisher z
    zmat = np.arctanh(conn)
    z_out_npy = os.path.join(outdir, f"sub-{subject}_task-{task}_{atlas_name}_conn_z.npy")
    np.save(z_out_npy, zmat)
    print("Saved Fisher-z ->", z_out_npy)

    # Plot correlation matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(conn, vmin=-1, vmax=1, cmap='RdBu_r', square=True, cbar_kws={'label':'r'})
    ax.set_title(f"sub-{subject} task-{task} {atlas_name} connectivity (r)")
    plot_file = os.path.join(outdir, f"sub-{subject}_task-{task}_{atlas_name}_conn.png")
    plt.tight_layout()
    plt.savefig(plot_file, dpi=200)
    plt.close(fig)
    print("Saved connectivity figure ->", plot_file)

    print("All done. Outputs are in:", outdir)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description="Extract ROI timeseries and compute FC from fMRIPrep outputs")
    p.add_argument('--project-dir', required=True, help='Path to project root (contains data/ and derivatives/)')
    p.add_argument('--subject', required=True, help='two-digit subject id, e.g. 01')
    p.add_argument('--task', default='rest', help='task name used in filenames (default: rest)')
    p.add_argument('--atlas', default='schaefer200', choices=['schaefer200', 'schaefer400', 'aal'], help='atlas name')
    p.add_argument('--outdir', default=None, help='where to save outputs (default: derivatives/connectivity)')
    p.add_argument('--tr', type=float, default=None, help='override TR in seconds if header not available')
    args = p.parse_args()
    main(args)
