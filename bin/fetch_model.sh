#!/bin/sh
# Download Laya into models/laya-multilingual, or into the directory given as $1:
#   - the upstream checkpoint (Apache-2.0, convaiinnovations/laya-multilingual),
#     used by every backend
#   - on macOS, laya-coreml's Neural Engine package
#     (aac6fef/laya-multilingual-coreml-ane) into coreml/, used by the "coreml"
#     backend. Set LAYA_COREML=1 to fetch it elsewhere, LAYA_COREML=0 to skip it.
set -e
DEST="${1:-$(dirname "$0")/../models/laya-multilingual}"

fetch() { # base-url file dest-prefix
  if [ -s "$DEST/$3$2" ]; then echo "have $3$2"; return; fi
  echo "fetching $3$2"
  mkdir -p "$(dirname "$DEST/$3$2")"
  curl -fL --retry 3 -o "$DEST/$3$2.part" "$1/$2"
  mv "$DEST/$3$2.part" "$DEST/$3$2"
}

BASE="https://huggingface.co/convaiinnovations/laya-multilingual/resolve/main"
for f in rl_agent_config.json encoder/config.json tokenizer/tokenizer.json tokenizer/tokenizer_config.json model.safetensors; do
  fetch "$BASE" "$f" ""
done

COREML="${LAYA_COREML:-}"
if [ -z "$COREML" ]; then
  if [ "$(uname)" = "Darwin" ]; then COREML=1; else COREML=0; fi
fi
if [ "$COREML" = "1" ]; then
  ANE="https://huggingface.co/aac6fef/laya-multilingual-coreml-ane/resolve/main"
  for f in coreml_config.json model.mlpackage/Manifest.json \
           model.mlpackage/Data/com.apple.CoreML/model.mlmodel \
           model.mlpackage/Data/com.apple.CoreML/weights/weight.bin; do
    fetch "$ANE" "$f" "coreml/"
  done
fi
echo "model ready in $DEST"
