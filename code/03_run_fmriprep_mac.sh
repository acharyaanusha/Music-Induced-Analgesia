#!/bin/bash

# --------------------------
# CONFIGURATION
# --------------------------

# Absolute path to BIDS dataset
DATA_DIR="/Users/anushaacharya/Projects/New_project/my-fmri-project/data/ds001928"

# Absolute path to output derivatives
OUT_DIR="/Users/anushaacharya/Projects/New_project/my-fmri-project/derivatives/fmriprep"

# FreeSurfer license file
FS_LICENSE="/Users/anushaacharya/Projects/New_project/my-fmri-project/license.txt"

# Number of threads and memory (MB)
NTHREADS=4
MEM_MB=16000

# Output space
OUTPUT_SPACES="MNI152NLin2009cAsym"

# Docker image
DOCKER_IMAGE="nipreps/fmriprep:latest"

# --------------------------
# LIMIT THREADING TO AVOID OMP ERRORS
# --------------------------
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# --------------------------
# DETECT VALID SUBJECTS
# --------------------------
echo "Detecting valid subjects in dataset..."
SUBJECTS=()
for d in "$DATA_DIR"/sub-*; do
    T1="$d"/anat/"$(basename $d)"_T1w.nii.gz
    if [ -f "$T1" ]; then
        subj=$(basename $d)
        SUBJECTS+=($subj)
    else
        echo "Skipping corrupted or incomplete subject: $(basename $d)"
    fi
done

if [ ${#SUBJECTS[@]} -eq 0 ]; then
    echo "No valid subjects found. Exiting."
    exit 1
fi

echo "Valid subjects: ${SUBJECTS[@]}"

# --------------------------
# RUN FMRIPREP USING DOCKER
# --------------------------
docker run -ti --rm \
  -e OMP_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 \
  -v "$DATA_DIR:/data:ro" \
  -v "$OUT_DIR:/out" \
  -v "$FS_LICENSE:/license.txt:ro" \
  $DOCKER_IMAGE \
  /data /out participant \
  --participant-label ${SUBJECTS[@]} \
  --nthreads $NTHREADS \
  --mem_mb $MEM_MB \
  --output-spaces $OUTPUT_SPACES \
  --fs-license-file /license.txt \
  --fs-no-reconall
