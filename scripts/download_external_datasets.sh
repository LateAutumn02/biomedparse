#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/external_datasets/raw"
LOG_DIR="${ROOT_DIR}/external_datasets/logs"
mkdir -p "$OUT_DIR" "$LOG_DIR"

LOG_FILE="${LOG_DIR}/download_external_datasets_$(date '+%Y%m%d_%H%M%S').log"
LATEST_LOG="${LOG_DIR}/download_external_datasets_latest.log"
ln -sf "$(basename "$LOG_FILE")" "$LATEST_LOG"

# The server may inherit a dead local proxy from an interactive shell. Downloads
# should use direct connections unless the caller explicitly edits this script.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOG_FILE"
}

free_gb() {
  df -BG "$OUT_DIR" | awk 'NR==2 {gsub("G","",$4); print $4}'
}

need_space() {
  local min_gb="$1"
  local avail
  avail="$(free_gb)"
  if [ "$avail" -lt "$min_gb" ]; then
    log "SKIP: free space ${avail}GB < required ${min_gb}GB"
    return 1
  fi
  return 0
}

download_wget() {
  local name="$1"
  local url="$2"
  local target_dir="${OUT_DIR}/${name}"
  mkdir -p "$target_dir"
  log "START ${name}: ${url}"
  (
    cd "$target_dir" || exit 1
    wget -c --tries=20 --timeout=60 --waitretry=10 --show-progress "$url"
  ) >>"$LOG_FILE" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ]; then
    log "DONE ${name}"
  else
    log "FAIL ${name}: exit=${rc}"
  fi
  return "$rc"
}

download_hf() {
  local repo="$1"
  local name="$2"
  shift 2
  local target_dir="${OUT_DIR}/${name}"
  mkdir -p "$target_dir"
  log "START ${name}: HuggingFace dataset ${repo}"

  if command -v hf >/dev/null 2>&1; then
    HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
      hf download "$repo" "$@" --repo-type dataset --local-dir "$target_dir" --max-workers 4 \
      >>"$LOG_FILE" 2>&1
    local rc=$?
    if [ "$rc" -eq 0 ]; then
      log "DONE ${name}"
      return 0
    fi
    log "FAIL ${name}: exit=${rc}"
    return "$rc"
  fi

  log "FAIL ${name}: hf CLI not found"
  return 127
}

log "External dataset download queue started"
log "Output: ${OUT_DIR}"
log "Free space: $(free_gb)GB"

# 3D prostate MRI. Zenodo archive is the official source; HF mirror is used as fallback/easier resume.
if need_space 30; then
  download_hf "osbm/prostate158" "Prostate158_hf" "data.zip" "prostate158.py" || true
fi

# Independent 3D abdominal organ datasets. These are NIfTI/medical volumes, not project npz.
if need_space 120; then
  download_hf "Angelou0516/word" "WORD" || true
fi

if need_space 120; then
  download_hf "Angelou0516/flare22" "FLARE22" || true
fi

# Lung cancer GTV; likely NIfTI/RT-derived masks depending on mirror.
if need_space 80; then
  download_hf "Angelou0516/nsclc-radiomics" "NSCLC-Radiomics" || true
fi

cat > "${OUT_DIR}/AUTH_REQUIRED_DATASETS.txt" <<'EOF'
The following datasets were intentionally not downloaded in this unauthenticated queue:

1. PI-CAI
   Reason: Grand Challenge / challenge access token required for official data.
   Target: 3D bpMRI prostate cancer lesion data.

2. HECKTOR
   Reason: Grand Challenge account/API access required for official challenge packages.
   Target: 3D PET/CT head-neck GTVp/GTVn.

3. LIDC-IDRI / DICOM-LIDC-IDRI-Nodules
   Reason: TCIA/IDC data retriever or manifest-based download needed; raw CT is DICOM and annotations are XML/DICOM-SEG.
   Target: 3D CT lung nodule masks after conversion.

4. UCSF-BMSR
   Reason: AWS registry marks the S3 resource as controlled access; anonymous direct download returns 403.
   Target: 3D MRI brain metastasis masks after access approval.

All downloaded datasets still need conversion into this project's npz format before training.
EOF

log "Queue finished"
