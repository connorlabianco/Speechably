#!/usr/bin/env bash
# Deploy the current commit to a Hugging Face Docker Space.
# You run this yourself; it pushes to *your* Space with *your* token.
#
#   huggingface-cli login            # or: export HF_TOKEN=hf_...
#   scripts/deploy_space.sh connorlabianco/speechably
#
# The Space gets a snapshot of HEAD (no git history) with deploy/SPACE_README.md as its README,
# so the GitHub README stays free of Space front matter. In the Space's settings, add the secret
# SECRET_KEY (python -c "import secrets; print(secrets.token_hex(32))").
set -euo pipefail
SPACE="${1:?usage: scripts/deploy_space.sh <user>/<space-name>}"
ROOT="$(git rev-parse --show-toplevel)"
REV="$(git -C "$ROOT" rev-parse --short HEAD)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

python - "$SPACE" <<'PY'
import sys
from huggingface_hub import create_repo
create_repo(sys.argv[1], repo_type="space", space_sdk="docker", exist_ok=True)
PY

git -C "$ROOT" archive HEAD | tar -x -C "$TMP"
cp "$ROOT/deploy/SPACE_README.md" "$TMP/README.md"
rm -rf "$TMP/.github"

python - "$SPACE" "$TMP" "$REV" <<'PY'
import sys
from huggingface_hub import upload_folder
space, folder, rev = sys.argv[1:4]
upload_folder(repo_id=space, repo_type="space", folder_path=folder,
              commit_message=f"Deploy Speechably @ {rev}", delete_patterns=["*"])
print(f"Deployed {rev} -> https://huggingface.co/spaces/{space}")
PY
