#!/bin/bash
# Usage: bash 02_run_fmriprep.sh [SUBJECT_ID]
# Example: bash 02_run_fmriprep.sh 01

set -e  # exit on error

# ------------------------
# 1. Parameters
# ------------------------
SUBJECT_ID=${1:-01}  # default to sub-01 if not provided
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="$PROJECT_DIR/data/ds001928"
DERIV_DIR="$PROJECT_DIR/derivatives"
LICENSE_FILE="$PROJECT_DIR/license.txt"
VENV_DIR="$PROJECT_DIR/venv"

# ------------------------
# 2. Create virtual environment if missing
# ------------------------
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating Python virtual environment..."
    python3 -m venv "$VENV_DIR"
fi

# Activate venv
source "$VENV_DIR/bin/activate"

# ------------------------
# 3. Use venv paths for pip and python
# ------------------------
PIP_BIN="$VENV_DIR/bin/pip"
PYTHON_BIN="$VENV_DIR/bin/python3"

# Upgrade pip
$PIP_BIN install --upgrade pip

# Install OpenNeuro if missing
if ! $PYTHON_BIN -c "import openneuro" &> /dev/null; then
    echo "Installing openneuro-py..."
    $PIP_BIN install openneuro-py
fi

# ------------------------
# 4. Download subject if not present
# ------------------------
if [ ! -d "$DATA_DIR/sub-$SUBJECT_ID" ]; then
    echo "Downloading subject sub-$SUBJECT_ID from OpenNeuro..."
    "$VENV_DIR/bin/openneuro-py" download \
        --dataset ds001928 \
        --target-dir "$DATA_DIR" \
        --include sub-$SUBJECT_ID
fi

# Verify that at least one .nii.gz exists
if [ -z "$(find "$DATA_DIR/sub-$SUBJECT_ID" -name "*.nii.gz" | head -n1)" ]; then
    echo "ERROR: No NIfTI files found for sub-$SUBJECT_ID. Download may have failed."
    exit 1
fi

# ------------------------
# 5. Run fMRIPrep with Docker
# ------------------------
docker run --platform linux/amd64 -ti --rm \
    -v "$DATA_DIR:/data:ro" \
    -v "$DERIV_DIR:/out" \
    -v "$LICENSE_FILE:/license.txt" \
    nipreps/fmriprep:latest \
    /data /out participant \
    --fs-license-file /license.txt \
    --participant-label $SUBJECT_ID \
    --nthreads 4 --mem_mb 16000 \
    --output-spaces MNI152NLin2009cAsym

echo "fMRIPrep finished for sub-$SUBJECT_ID!"
