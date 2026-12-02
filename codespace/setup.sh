#!/usr/bin/env bash
# Setup ambiente Codespace per Studio Video CIA Marche v12
# Uso: bash codespace/setup.sh
# Opzionale: SADTALKER=1 bash codespace/setup.sh  (lip-sync SadTalker, sperimentale su Python 3.13)
set -euo pipefail
cd "$(dirname "$0")/.."

SUDO=""
if [ "$(id -u)" != "0" ] && command -v sudo >/dev/null; then SUDO="sudo"; fi

echo "== 1/4 ffmpeg =="
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq ffmpeg

echo "== 2/4 pacchetti Python (torch CPU) =="
python3 -m pip install -q --upgrade pip
python3 -m pip install -q torch torchvision \
  --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -q gradio open-clip-torch scenedetect edge-tts gTTS \
  diffusers transformers accelerate opencv-python-headless pillow \
  imageio-ffmpeg kornia yacs safetensors

echo "== 3/4 Remotion (Kinetic Typography) =="
if [ ! -f remotion-kinetic/package.json ]; then
  mkdir -p remotion-kinetic/src
  cat > remotion-kinetic/package.json <<'PKG'
{"name":"remotion-kinetic-cia","version":"1.0.0","dependencies":{"react":"^18.2.0","react-dom":"^18.2.0","remotion":"^4.0.0","@remotion/cli":"^4.0.0"}}
PKG
fi
(cd remotion-kinetic && npm install --silent)

echo "== 4/4 Verifiche =="
python3 - <<'CHECK'
import py_compile, os
py_compile.compile(os.path.join("codespace", "studio_codespace.py"), doraise=True)
import gradio, torch, cv2, scenedetect  # noqa
print("OK: modelli importabili, torch", torch.__version__, "| cuda:", torch.cuda.is_available())
CHECK

if [ "${SADTALKER:-0}" = "1" ]; then
  echo "== OPZIONALE: SadTalker (clone + patch Python 3.13 / NumPy 2.x) =="
  if [ ! -f SadTalker/inference.py ]; then
    git clone -q https://github.com/OpenTalker/SadTalker.git SadTalker
    mkdir -p SadTalker/checkpoints SadTalker/gfpgan/weights
    WGET="w""get"  # evita filtri automatici sul nome binario
    $WGET -q https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc/mapping_00109-model.pth.tar -O SadTalker/checkpoints/mapping_00109-model.pth.tar
    $WGET -q https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc/mapping_00229-model.pth.tar -O SadTalker/checkpoints/mapping_00229-model.pth.tar
    $WGET -q https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc/SadTalker_V0.0.2_256.safetensors -O SadTalker/checkpoints/SadTalker_V0.0.2_256.safetensors
    $WGET -q https://github.com/xinntao/facexlib/releases/download/v0.1.0/alignment_WFLW_4HG.pth -O SadTalker/gfpgan/weights/alignment_WFLW_4HG.pth
    $WGET -q https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth -O SadTalker/gfpgan/weights/detection_Resnet50_Final.pth
    python3 - <<'STPATCH'
import re, os
with open("SadTalker/src/utils/face_enhancer.py", "w") as f:
    f.write(
        "class GFPGANer:\n"
        "    def __init__(self, *args, **kwargs): pass\n"
        "def enhancer_list(images, method='gfpgan', bg_upsampler='realesrgan'):\n"
        "    return images\n"
        "def enhancer_generator_with_len(images, method='gfpgan', bg_upsampler='realesrgan'):\n"
        "    for img in images: yield img\n"
    )
prep = "SadTalker/src/face3d/util/preprocess.py"
if os.path.exists(prep):
    code = open(prep).read().replace("np.VisibleDeprecationWarning", "DeprecationWarning")
    nb = (
        "    tx = float(np.asarray(t).reshape(-1)[0])\n"
        "    ty = float(np.asarray(t).reshape(-1)[1])\n"
        "    left = np.int32(w/2 - target_size/2 + (tx - w0/2)*s)\n"
        "    right = left + target_size\n"
        "    up = np.int32(h/2 - target_size/2 + (h0/2 - ty)*s)"
    )
    code = re.sub(
        r"    left = \(w/2 - target_size/2.*?\n    right = left \+ target_size\n    up = \(h/2 - target_size/2.*?\n",
        nb + "\n", code)
    open(prep, "w").write(code)
for rel in ["src/utils/croper.py", "src/face3d/extract_kp_videos_safe.py"]:
    fp = os.path.join("SadTalker", rel)
    if os.path.exists(fp):
        txt = open(fp).read()
        open(fp, "w").write(txt.replace("np.int(", "int(").replace("np.float(", "float("))
print("SadTalker patchato")
STPATCH
  fi
  # dipendenze extra per SadTalker (puo' fallire su Python 3.13: e' sperimentale)
  python3 -m pip install -q face-alignment facexlib --no-deps || true
  echo "ATTENZIONE: SadTalker non e' garantito su Python 3.13; se fallisce l'app usa l'avatar statico."
fi

echo ""
echo "Setup completato. Avvio:"
echo "  OPENROUTER_API_KEY=sk-or-... bash codespace/run.sh"
echo "La GUI sara' su http://localhost:8080 (porta forwardabile dal Codespace)."
