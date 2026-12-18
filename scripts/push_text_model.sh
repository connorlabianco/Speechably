#!/usr/bin/env bash
# Publish the fine-tuned words model so the Space can load it (TEXT_AFFECT_MODEL).
# You run this yourself, on Pod, after `huggingface-cli login`:
#   scripts/push_text_model.sh runs/text-vad-roberta connorlabianco/speechably-text-vad
# Then set TEXT_AFFECT_MODEL=connorlabianco/speechably-text-vad in the Space settings (or as a Docker build arg).
set -euo pipefail
DIR="${1:?model folder}"; REPO="${2:?<user>/<repo>}"
python - "$DIR" "$REPO" <<'PY'
import sys
from huggingface_hub import create_repo, upload_folder
d, repo = sys.argv[1:3]
create_repo(repo, repo_type="model", exist_ok=True)
upload_folder(repo_id=repo, folder_path=d, allow_patterns=["*.json", "*.txt", "*.safetensors", "vad_head.pt", "merges.txt", "vocab.json"],
              commit_message="Speechably words model: RoBERTa-base fine-tuned on EmoBank (test CCC V .82 / A .56 / D .52)")
print("pushed", repo)
PY
