# @title Cella 1: Installazione Ambiente Completo + Patch SadTalker & Remotion (v12)
%pip install -q gradio open-clip-torch scenedetect edge-tts gTTS diffusers transformers accelerate bitsandbytes opencv-python-headless pillow face-alignment imageio-ffmpeg kornia yacs safetensors
%pip install -q --no-deps facexlib

!apt-get update -qq && apt-get install -y -qq ffmpeg libnss3 libatk1.0-0 libatk-bridge2.0-0 libcups2 \
  libdrm2 libxkbcommon0 libxcomposite1 libxdamage1 libxfixes3 libxrandr2 \
  libgbm1 libasound2t64 libpango-1.0-0 libcairo2

import os, re, subprocess

# 1. Setup progetto Remotion Kinetic Typography
os.makedirs("/content/remotion-kinetic/src", exist_ok=True)
with open("/content/remotion-kinetic/package.json", "w") as f:
    f.write('{"name":"remotion-kinetic-cia","version":"1.0.0","dependencies":{"react":"^18.2.0","react-dom":"^18.2.0","remotion":"^4.0.0","@remotion/cli":"^4.0.0"}}')
subprocess.run(["npm", "install", "--silent"], cwd="/content/remotion-kinetic", check=True)

# 2. Download SadTalker e pesi dei modelli facciali
if not os.path.exists("/content/SadTalker/inference.py"):
    subprocess.run(["git", "clone", "-q", "https://github.com/OpenTalker/SadTalker.git", "/content/SadTalker"], check=True)
    os.makedirs("/content/SadTalker/checkpoints", exist_ok=True)
    os.makedirs("/content/SadTalker/gfpgan/weights", exist_ok=True)
    weights = [
        ("https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc/mapping_00109-model.pth.tar", "/content/SadTalker/checkpoints/mapping_00109-model.pth.tar"),
        ("https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc/mapping_00229-model.pth.tar", "/content/SadTalker/checkpoints/mapping_00229-model.pth.tar"),
        ("https://github.com/OpenTalker/SadTalker/releases/download/v0.0.2-rc/SadTalker_V0.0.2_256.safetensors", "/content/SadTalker/checkpoints/SadTalker_V0.0.2_256.safetensors"),
        ("https://github.com/xinntao/facexlib/releases/download/v0.1.0/alignment_WFLW_4HG.pth", "/content/SadTalker/gfpgan/weights/alignment_WFLW_4HG.pth"),
        ("https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth", "/content/SadTalker/gfpgan/weights/detection_Resnet50_Final.pth"),
    ]
    for url, dst in weights:
        subprocess.run(["wget", "-q", url, "-O", dst], check=True)

# 3. Patch permanenti su SadTalker per Python 3.13 / NumPy 2.x e GFPGANer opzionale
fe_path = "/content/SadTalker/src/utils/face_enhancer.py"
with open(fe_path, "w") as f:
    f.write(
        "class GFPGANer:\n"
        "    def __init__(self, *args, **kwargs): pass\n"
        "def enhancer_list(images, method='gfpgan', bg_upsampler='realesrgan'):\n"
        "    return images\n"
        "def enhancer_generator_with_len(images, method='gfpgan', bg_upsampler='realesrgan'):\n"
        "    for img in images: yield img\n"
    )

prep_path = "/content/SadTalker/src/face3d/util/preprocess.py"
if os.path.exists(prep_path):
    with open(prep_path, "r") as f:
        code = f.read()
    code = code.replace("np.VisibleDeprecationWarning", "DeprecationWarning")
    new_block = """    tx = float(np.asarray(t).reshape(-1)[0])
    ty = float(np.asarray(t).reshape(-1)[1])
    left = np.int32(w/2 - target_size/2 + (tx - w0/2)*s)
    right = left + target_size
    up = np.int32(h/2 - target_size/2 + (h0/2 - ty)*s)"""
    code = re.sub(
        r"    left = \(w/2 - target_size/2.*?\n    right = left \+ target_size\n    up = \(h/2 - target_size/2.*?\n",
        new_block + "\n",
        code
    )
    with open(prep_path, "w") as f:
        f.write(code)

for rel in ["src/utils/croper.py", "src/face3d/extract_kp_videos_safe.py"]:
    fp = os.path.join("/content/SadTalker", rel)
    if os.path.exists(fp):
        with open(fp, "r") as f:
            txt = f.read()
        with open(fp, "w") as f:
            f.write(txt.replace("np.int(", "int(").replace("np.float(", "float("))

res = subprocess.run(
    ["python", "-c", "import sys; sys.path.insert(0, '/content/SadTalker'); import inference; print('OK')"],
    capture_output=True, text=True
)
print("✅ Cella 1 completata! Stato SadTalker:", res.stdout.strip() or res.stderr[-300:])
