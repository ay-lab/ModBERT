#!/usr/bin/env bash
#
# Download ModBERT pretrained weights from the GitHub release and verify them.
#
#   ./download_weights.sh             # both checkpoints, default tag
#   ./download_weights.sh v1.0        # both checkpoints, specific tag
#   ./download_weights.sh v1.0 modbert   # just the main checkpoint
#
# Weights are not stored in the git repository: GitHub blocks files over 100 MiB.
# They are attached to a release instead, and land next to the config and model
# definition that are already in this repo.

set -euo pipefail

TAG="${1:-latest}"
WANT="${2:-all}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# The repository is read from the git remote, so this fallback only matters when
# the script is run outside a checkout (e.g. downloaded on its own).
DEFAULT_REPO="ay-lab/ModBERT"

detect_repo() {
  local url
  url="$(git -C "$ROOT" remote get-url origin 2>/dev/null)" || return 1
  url="${url%.git}"
  case "$url" in
    *github.com*) printf '%s\n' "${url#*github.com}" | sed 's#^[:/]##' ;;
    *) return 1 ;;
  esac
}

REPO="$(detect_repo || true)"
REPO="${REPO:-$DEFAULT_REPO}"

if [[ "$TAG" == "latest" ]]; then
  BASE="https://github.com/${REPO}/releases/latest/download"
else
  BASE="https://github.com/${REPO}/releases/download/${TAG}"
fi

echo "Repository: ${REPO}   release: ${TAG}"

# target directory : release asset name
CHECKPOINTS=(
  "model:modbert.safetensors"
  "model_no_5mC:modbert_no_5mc.safetensors"
)

# Files shared by every checkpoint, kept under version control in model/.
SHARED=(config.json modeling_modbert.py tokenizer.json tokenizer_config.json special_tokens_map.json)

command -v curl >/dev/null || { echo "error: curl is required" >&2; exit 1; }

if command -v sha256sum >/dev/null; then
  SHA_CHECK=(sha256sum -c -)
elif command -v shasum >/dev/null; then
  SHA_CHECK=(shasum -a 256 -c -)
else
  SHA_CHECK=()
  echo "warning: no sha256sum or shasum found; skipping checksum verification" >&2
fi

echo "Fetching checksum manifest for ${TAG}..."
MANIFEST="$(mktemp)"
trap 'rm -f "$MANIFEST"' EXIT
curl -fsSL "${BASE}/SHA256SUMS" -o "$MANIFEST" || {
  echo "error: could not fetch ${BASE}/SHA256SUMS" >&2
  echo "       check that release ${TAG} exists at https://github.com/${REPO}/releases" >&2
  exit 1
}

for entry in "${CHECKPOINTS[@]}"; do
  dir="${entry%%:*}"
  asset="${entry##*:}"

  if [[ "$WANT" != "all" && "$WANT" != "$dir" && "$WANT" != "${asset%.safetensors}" ]]; then
    continue
  fi

  target="${ROOT}/${dir}"
  mkdir -p "$target"

  # Every checkpoint needs its own copy of the config and model definition.
  if [[ "$dir" != "model" ]]; then
    for f in "${SHARED[@]}"; do
      if [[ -f "${ROOT}/model/${f}" && ! -f "${target}/${f}" ]]; then
        cp "${ROOT}/model/${f}" "${target}/${f}"
      fi
    done
  fi

  dest="${target}/model.safetensors"
  if [[ -f "$dest" ]]; then
    echo "${dir}/model.safetensors already present; skipping download (delete it to re-fetch)"
  else
    echo "Downloading ${asset} -> ${dir}/model.safetensors"
    curl -fL --progress-bar "${BASE}/${asset}" -o "${dest}.part"
    mv "${dest}.part" "$dest"
  fi

  if [[ ${#SHA_CHECK[@]} -gt 0 ]]; then
    expected="$(awk -v a="$asset" '$2 == a || $2 == "*"a {print $1}' "$MANIFEST")"
    if [[ -z "$expected" ]]; then
      echo "warning: ${asset} not listed in SHA256SUMS; cannot verify" >&2
    else
      echo "Verifying ${dir}/model.safetensors..."
      ( cd "$target" && echo "${expected}  model.safetensors" | "${SHA_CHECK[@]}" )
    fi
  fi
done

echo
echo "Done. Load a checkpoint with:"
echo "  python -c \"from transformers import AutoModelForMaskedLM; \\"
echo "             AutoModelForMaskedLM.from_pretrained('model', trust_remote_code=True)\""
