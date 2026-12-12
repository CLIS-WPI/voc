#!/usr/bin/env bash
set -euo pipefail
IMAGE="${1:-isaclab:1.0.0}"
ID="$(docker image inspect "$IMAGE" --format '{{.Id}}')"
SIZE="$(docker image inspect "$IMAGE" --format '{{.Size}}')"
mkdir -p locks
python3 - "$IMAGE" "$ID" "$SIZE" <<'PY'
import json,sys,datetime
image,digest,size=sys.argv[1:4]
json.dump({"image":image,"image_digest":digest,"size_bytes":int(size),
           "recorded_utc":datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "base":"nvidia/cuda:13.0.0-devel-ubuntu22.04@sha256:e2643be902109ce09777070c45834c74c76f89a1df84ade6455c0e8013312f3f",
           "note":"local image ID; registry digest is not assigned without push"},
          open("locks/image.json","w"), indent=2)
PY
echo "recorded $ID"
