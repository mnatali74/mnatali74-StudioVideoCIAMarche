# -*- coding: utf-8 -*-
# Studio Video CIA Marche v12 — versione GitHub Codespace
# Generata da colab/cella2_studio.py con questi adattamenti:
#   * Nessuna dipendenza da Google Colab: API key SOLO da variabile d'ambiente
#     OPENROUTER_API_KEY (export prima dell'avvio o nei secrets del Codespace).
#   * Output locale in ./CIA_Video_Studio (override: OUT_DIR).
#   * remotion-kinetic e SadTalker cercati accanto allo script
#     (override: REMOTION_KINETIC_DIR / SADTALKER_DIR; SadTalker e XTTS restano
#     opzionali: senza di loro si usa Edge-TTS/gTTS e avatar statico).
#   * App esposta su 0.0.0.0:PORT (default 8080) per il port forwarding Codespace.
#   * FIX B3: zoompan con d=1 e 'in' al posto di 'on' su input video
#     (prima ogni frame veniva duplicato n_frames volte: ~70 min di B-roll per una
#     scena da 10 s).
#
# Avvio: bash codespace/setup.sh && OPENROUTER_API_KEY=sk-or-... bash codespace/run.sh
# @title Cella 2: Studio Video CIA Marche v12 (SigLIP + OpenRouter + Kinetic DUOTONE + SadTalker Lip-Sync + 3 Tab)
import os
import re
import json
import base64
import shutil
import asyncio
import tempfile
import subprocess
import urllib.request
from io import BytesIO
from datetime import datetime
import cv2
import numpy as np
import torch
import open_clip
import edge_tts
import gradio as gr
from PIL import Image, ImageDraw
from diffusers import AutoPipelineForText2Image
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector

os.environ["COQUI_TOS_AGREED"] = "1"
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(_BASE_DIR, "CIA_Video_Studio"))
REMOTION_KINETIC_DIR = os.environ.get(
    "REMOTION_KINETIC_DIR", os.path.join(_BASE_DIR, "remotion-kinetic")
)
SADTALKER_DIR = os.environ.get("SADTALKER_DIR", os.path.join(_BASE_DIR, "SadTalker"))

def get_openrouter_key():
    return os.environ.get("OPENROUTER_API_KEY", "").strip()

OR_TEXT_MODELS = [
    "deepseek/deepseek-v4.1-flash",
    "qwen/qwen3.7-flash",
    "google/gemini-2.5-flash-lite",
    "anthropic/claude-sonnet-4.6"
]

OR_IMAGE_MODELS = {
    "Nano Banana 2 Lite ($1.50/1M - Miglior Qualità/Prezzo)": "google/gemini-3.1-flash-lite-image",
    "Nano Banana 2 ($3.00/1M - Alta Definizione)": "google/gemini-3.1-flash-image",
    "Nano Banana 2.1 ($7.50/1M - Top Realism)": "google/gemini-nano-banana-2.1",
    "SDXL-Turbo Locale (Gratuito su GPU Colab)": "LOCAL_SDXL"
}

SD_MODEL_ID = "stabilityai/sdxl-turbo"
VISION_MODEL_NAME = "ViT-SO400M-14-SigLIP-384"

_sd_pipe, _xtts_model, _clip_model, _clip_preprocess, _clip_tokenizer = None, None, None, None, None

STILI_GRAFICI = {
    "Fotografia Documentaristica": (
        "cinematic editorial photograph of {soggetto}, golden hour natural lighting, "
        "shallow depth of field, rich colors, National Geographic documentary style"
    ),
    "Illustrazione Editoriale Moderna": (
        "modern editorial vector illustration of {soggetto}, flat design with rich textures, "
        "warm natural colors and emerald green accents, clean institutional infographic aesthetic, high detail"
    ),
    "3D Isometrico (Infografica)": (
        "clean 3D isometric miniature diorama of {soggetto}, soft studio lighting, "
        "vibrant natural greens and warm earth tones, modern corporate explainer style, sharp focus"
    ),
    "Acquerello Marchigiano": (
        "artistic watercolor painting of {soggetto}, soft brushstrokes, "
        "sunlit Italian countryside palette, rich warm light, fine art editorial illustration"
    )
}

STILI_KINETIC = [
    "Mix Automatico (Alterna tutti gli stili)",
    "Duotone Title 1 (Bicolore ad alto contrasto + Bande Split)",
    "Pop & Highlight (Rimbalzo elastico + Evidenziatore)",
    "Slide Lateral Slam (Ingresso laterale + Barra luminosa)",
    "Reveal Wipe (Svelamento progressivo riga per riga)",
    "Zoom Impact (Ingrandimento cinematografico centrale)"
]

VOCI_EDGE = {
    "Giuseppe (Maschile - Caldo e Autorevole)": "it-IT-GiuseppeNeural",
    "Isabella (Femminile - Naturale ed Espressiva)": "it-IT-IsabellaNeural",
    "Elsa (Femminile - Chiara e Istituzionale)": "it-IT-ElsaNeural",
    "Diego (Maschile - Dinamico)": "it-IT-DiegoNeural"
}

TESTO_DEFAULT = """[KINETIC: L'Appennino Marchigiano]
L’Appennino marchigiano è un territorio straordinario, ricco di storia, biodiversità e tradizioni. Ma per chi lavora la terra o alleva bestiame in montagna, ogni giorno è una sfida contro la pendenza dei terreni, le basse temperature, le stagioni più brevi e la distanza dai mercati.
---
[IMG: steep Apennine mountain pastures and rural farms in Italy at sunrise]
Eppure, se queste valli restano vive, curate e sicure, lo dobbiamo proprio alla presenza tenace delle aziende agricole e zootecniche che presidiando il territorio contrastano lo spopolamento.
---
[KINETIC: Intervento SRB01 • CSR 2023-2027]
Per evitare l'abbandono di queste aree fragili, la Regione Marche, nell'ambito del Complemento di Sviluppo Rurale 2023-2027, attiva l'Intervento SRB01: Sostegno alle zone con svantaggi naturali in montagna, compensando i maggiori costi sostenuti dagli agricoltori.
---
[IMG: cows and sheep grazing on lush green mountain meadow in central Italy]
I beneficiari sono gli agricoltori in attività nelle zone montane della Regione Marche delimitate dall’Unione Europea: aziende zootecniche, seminative, foraggere e produzioni ortofrutticole di qualità.
---
[KINETIC: Indennità Annuale per Ettaro]
Il contributo viene erogato annualmente per ogni ettaro di Superficie Agricola Utilizzata ammissibile, con criteri di progressività e domande gestite annualmente secondo le scadenze AGEA."""


def log_riga(msg):
    return f"[{datetime.now().strftime('%H:%M:%S')}] ➤ {msg}"


def estrai_path_gradio(item):
    if item is None:
        return None
    if isinstance(item, str):
        return item
    if hasattr(item, "name"):
        return item.name
    if isinstance(item, dict) and "path" in item:
        return item["path"]
    return None


def file_valido(path):
    p = estrai_path_gradio(path)
    return bool(p and isinstance(p, str) and os.path.exists(p) and os.path.getsize(p) > 2000)


def ottieni_durata(path):
    p = estrai_path_gradio(path)
    if not file_valido(p):
        return 0.0
    res = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", p],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        return float(res.stdout.strip())
    except ValueError:
        return 0.0


# --- CARICAMENTO MODELLI ON-DEMAND ---
def carica_siglip():
    global _clip_model, _clip_preprocess, _clip_tokenizer
    if _clip_model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _clip_model, _, _clip_preprocess = open_clip.create_model_and_transforms(
            VISION_MODEL_NAME, pretrained="webli", device=device
        )
        _clip_model.eval()
        _clip_tokenizer = open_clip.get_tokenizer(VISION_MODEL_NAME)
    return _clip_model, _clip_preprocess, _clip_tokenizer


def carica_sd_turbo():
    global _sd_pipe
    if _sd_pipe is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda":
            _sd_pipe = AutoPipelineForText2Image.from_pretrained(
                SD_MODEL_ID, torch_dtype=torch.float16, variant="fp16"
            ).to("cuda")
        else:
            _sd_pipe = AutoPipelineForText2Image.from_pretrained(
                SD_MODEL_ID, torch_dtype=torch.float32
            ).to("cpu")
    return _sd_pipe


def carica_xtts():
    global _xtts_model
    if _xtts_model is None:
        from TTS.api import TTS
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _xtts_model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    return _xtts_model


# --- OPENROUTER API ---
def chiama_openrouter_testo(system_prompt, user_prompt, model="deepseek/deepseek-v4.1-flash", temperature=0.25):
    api_key = get_openrouter_key()
    if not api_key:
        raise ValueError("Imposta la variabile d'ambiente OPENROUTER_API_KEY (export o secrets del Codespace)!")

    url = "https://openrouter.ai/api/v1/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://colab.research.google.com",
        "X-Title": "CIA Marche Studio v12"
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"].strip()


def genera_immagine_openrouter(prompt_completo, model_id="google/gemini-3.1-flash-lite-image"):
    api_key = get_openrouter_key()
    if not api_key:
        raise ValueError("API Key OpenRouter mancante")

    url = "https://openrouter.ai/api/v1/chat/completions"
    payload = {
        "model": model_id,
        "modalities": ["image", "text"],
        "messages": [
            {"role": "user", "content": f"Generate a square 1:1 high-quality editorial image: {prompt_completo}"}
        ]
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://colab.research.google.com",
        "X-Title": "CIA Marche Studio v12"
    }
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    if "images" in msg and msg["images"]:
        b64_data = msg["images"][0]["image_url"]["url"].split(",", 1)[1]
        return Image.open(BytesIO(base64.b64decode(b64_data))).convert("RGBA")
    raise RuntimeError(f"Nessuna immagine restituita da {model_id}")


# --- TAB 1: VOCE CLONATA ---
def genera_voce_clonata(testo, campione_path, out_wav):
    tts = carica_xtts()
    tts.tts_to_file(text=testo, speaker_wav=campione_path, language="it", file_path=out_wav)


def salva_e_testa_voce_avatar(campione_audio, frase_test, drive_out):
    if not campione_audio:
        return "❌ Carica prima un file audio pulito (10-20s).", None
    os.makedirs(drive_out, exist_ok=True)
    voce_ufficiale = os.path.join(drive_out, "voce_avatar_ufficiale.wav")
    subprocess.run([
        "ffmpeg", "-y", "-i", campione_audio, "-ar", "22050", "-ac", "1", voce_ufficiale
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    test_out = os.path.join(drive_out, "test_voce_clonata.wav")
    testo = frase_test.strip() or "Buongiorno, questa è la mia voce clonata per i video informativi di CIA Marche."
    genera_voce_clonata(testo, voce_ufficiale, test_out)
    return f"✅ Voce salvata in {voce_ufficiale}! Ascolta l'anteprima qui sotto.", test_out


# --- REGIA AI & ANALISI CONTENUTI ---
def pianifica_copione_con_ia(testo_grezzo, modello_or):
    if not testo_grezzo or not testo_grezzo.strip():
        return "", "❌ Inserisci prima il testo della narrazione."

    sys_prompt = (
        "Sei un regista televisivo e motion designer. Dividi il copione italiano dell'utente in blocchi "
        "separati da una riga con '---', MANTENENDO INTEGRALE E IDENTICA OGNI SINGOLA PAROLA DEL TESTO PARLATO DELL'UTENTE.\n"
        "Per OGNI blocco, aggiungi solo una prima riga con il tag visivo:\n"
        "- [KINETIC: Titolo Breve max 4 parole] se il blocco contiene concetti chiave, norme, numeri, sigle (SRB01, CSR, AGEA) o aperture/chiusure.\n"
        "- [IMG: descrizione visiva fotografica in inglese di 8-14 parole] se il blocco descrive paesaggi, animali, colture o agricoltori.\n"
        "IMPORTANTE: NON riassumere e NON tagliare mai il testo parlato dell'utente."
    )
    testo_pianificato = chiama_openrouter_testo(sys_prompt, testo_grezzo, model=modello_or, temperature=0.2)
    n_scene = len([b for b in testo_pianificato.split("---") if b.strip()])
    return testo_pianificato, f"✅ Copione pianificato con {modello_or} in {n_scene} scene (testo parlato preservato al 100%)!"


def estrai_dettagli_scena_ai(tipo, tag_val, corpo, modello_or):
    sys_prompt = (
        "Sei un art director e montatore video. Analizza il segmento italiano e rispondi in JSON puro con due chiavi:\n"
        "1. 'righe': lista di max 3 frasi sintetiche in italiano (max 5 parole per riga) con 1-2 parole chiave tra **doppi asterischi** per la grafica cinetica.\n"
        "2. 'query_video': lista di 2 brevi descrizioni in inglese (6-10 parole) delle riprese video reali da cercare nel girato.\n"
        "Rispondi SOLO con JSON valido."
    )
    try:
        risp = chiama_openrouter_testo(sys_prompt, f"Titolo: {tag_val}\nTesto: {corpo}", model=modello_or, temperature=0.2)
        m = re.search(r'\{.*\}', risp, flags=re.DOTALL)
        data = json.loads(m.group(0)) if m else {}
        righe = [r.strip() for r in data.get("righe", []) if r.strip()][:3]
        queries = [q.strip() for q in data.get("query_video", []) if q.strip()][:2]
        if righe and queries:
            return righe, queries
    except Exception:
        pass

    frasi = [f.strip() for f in re.split(r'(?<=[.!?])\s+', corpo) if len(f.strip()) > 6]
    return (frasi[:2] if frasi else [f"**{tag_val}**"]), [tag_val if tipo == "IMG" else "Italian mountain countryside agriculture"]


# --- INDICIZZAZIONE MULTI-VIDEO CON SIGLIP ---
def indicizza_tutti_video_siglip(video_paths):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess, _ = carica_siglip()
    catalogo = []

    for v_idx, v_path in enumerate(video_paths):
        video = open_video(v_path)
        sm = SceneManager()
        sm.add_detector(ContentDetector(threshold=25.0))
        sm.detect_scenes(video)
        scenes = sm.get_scene_list()

        if not scenes:
            cap_t = cv2.VideoCapture(v_path)
            fps_t = cap_t.get(cv2.CAP_PROP_FPS) or 25.0
            dur_t = (cap_t.get(cv2.CAP_PROP_FRAME_COUNT) or 120) / fps_t
            cap_t.release()
            scenes = [(t, min(t + 4.0, dur_t)) for t in range(0, max(1, int(dur_t)), 4)]
        else:
            scenes = [(s[0].seconds, s[1].seconds) for s in scenes]

        cap = cv2.VideoCapture(v_path)
        for st, en in scenes:
            if (en - st) < 1.5:
                continue
            t_cur = st
            while t_cur + 1.5 <= en:
                t_nxt = min(t_cur + 4.5, en)
                tensors = []
                for ratio in (0.25, 0.50, 0.75):
                    cap.set(cv2.CAP_PROP_POS_MSEC, (t_cur + (t_nxt - t_cur) * ratio) * 1000.0)
                    ret, frame = cap.read()
                    if ret:
                        img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        tensors.append(preprocess(img_pil))
                if tensors:
                    batch = torch.stack(tensors).to(device)
                    with torch.no_grad():
                        feats = model.encode_image(batch)
                        feats /= feats.norm(dim=-1, keepdim=True)
                        mean_f = feats.mean(dim=0, keepdim=True)
                        mean_f /= mean_f.norm(dim=-1, keepdim=True)
                    catalogo.append({
                        "video_idx": v_idx,
                        "path": v_path,
                        "start": t_cur,
                        "end": t_nxt,
                        "durata": t_nxt - t_cur,
                        "embedding": mean_f,
                        "utilizzi": 0
                    })
                t_cur = t_nxt
        cap.release()
    return catalogo


def crea_spezzone_video_bilanciato(catalogo, num_video_caricati, queries_en, durata_target, temp_dir, idx, W, H, FPS_OUT):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, tokenizer = carica_siglip()

    tokens = tokenizer(queries_en).to(device)
    with torch.no_grad():
        t_feats = model.encode_text(tokens)
        t_feats /= t_feats.norm(dim=-1, keepdim=True)

    coperto = 0.0
    sub_segs = []
    sub_i = 0

    while coperto < durata_target - 0.05:
        video_preferito = (idx + sub_i) % max(1, num_video_caricati)

        for c in catalogo:
            sim = (c["embedding"] @ t_feats.T).max().item()
            bonus_video = 0.25 if (num_video_caricati > 1 and c["video_idx"] == video_preferito) else 0.0
            penalita_uso = c["utilizzi"] * 0.40
            c["rank_score"] = sim + bonus_video - penalita_uso

        candidati = sorted(catalogo, key=lambda x: x["rank_score"], reverse=True)
        scelta = candidati[0]
        scelta["utilizzi"] += 1

        rim = durata_target - coperto
        dur_t = min(scelta["durata"], max(2.8, rim))
        if rim < 2.8:
            dur_t = rim

        seg_p = os.path.join(temp_dir, f"bg_{idx:03d}_{sub_i:02d}.mp4")

        n_frames = max(15, int(round(dur_t * FPS_OUT)))
        if (idx + sub_i) % 2 == 0:
            zp = f"zoompan=z='1+0.03*(in/{n_frames})':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS_OUT}"
        else:
            zp = f"zoompan=z='1.03-0.03*(in/{n_frames})':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d=1:s={W}x{H}:fps={FPS_OUT}"

        vf = (
            f"scale={int(W*1.06)}:{int(H*1.06)}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={int(W*1.06)}:{int(H*1.06)},{zp},eq=contrast=1.03:saturation=1.06,format=yuv420p"
        )
        subprocess.run([
            "ffmpeg", "-y", "-stream_loop", "-1", "-ss", f"{scelta['start']:.2f}", "-t", f"{dur_t:.2f}",
            "-i", scelta["path"], "-vf", vf, "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            seg_p
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        sub_segs.append(seg_p)
        coperto += dur_t
        sub_i += 1

    out_base = os.path.join(temp_dir, f"base_scena_{idx:03d}.mp4")
    if len(sub_segs) == 1:
        shutil.copy2(sub_segs[0], out_base)
    else:
        clist = os.path.join(temp_dir, f"clist_{idx:03d}.txt")
        with open(clist, "w") as f:
            for p in sub_segs:
                f.write(f"file '{p}'\n")
        subprocess.run([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", clist,
            "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", out_base
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out_base


# --- POSIZIONAMENTO OPENCV AVATAR ---
def calcola_coordinate_avatar(video_path, W, H, av_size, margine):
    mappa = {
        "Basso-Destra":   (W - av_size - margine, H - av_size - margine),
        "Basso-Sinistra": (margine, H - av_size - margine),
        "Alto-Destra":    (W - av_size - margine, margine),
        "Alto-Sinistra":  (margine, margine),
    }
    cap = cv2.VideoCapture(video_path)
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(tot // 2, 0))
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        return mappa["Basso-Destra"]

    frame = cv2.resize(frame, (W, H))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 180)
    faces = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml").detectMultiScale(gray, 1.1, 4, minSize=(30, 30))

    best_pos, best_score = mappa["Basso-Destra"], float("inf")
    for _, (x, y) in mappa.items():
        score = float(np.mean(edges[y:y+av_size, x:x+av_size]))
        for (fx, fy, fw, fh) in faces:
            if not (x + av_size < fx or x > fx + fw or y + av_size < fy or y > fy + fh):
                score += 1000.0
        if score < best_score:
            best_score, best_pos = score, (x, y)
    return best_pos


# --- GENERAZIONE IMMAGINE INRIQUADRATA (NANO BANANA 2 LITE O SDXL-TURBO) ---
def genera_grafica_incorniciata(prompt_en, stile, out_png, modello_img_label, forma="cerchio", size=840, preview_mode=False):
    prompt = STILI_GRAFICI.get(stile, list(STILI_GRAFICI.values())[0]).format(soggetto=prompt_en)
    model_id = OR_IMAGE_MODELS.get(modello_img_label, "google/gemini-3.1-flash-lite-image")
    img = None

    if model_id != "LOCAL_SDXL":
        try:
            img = genera_immagine_openrouter(prompt, model_id=model_id)
        except Exception as e:
            print(f"⚠️ Errore con {model_id} ({e}), passaggio automatico a SDXL-Turbo locale...")

    if img is None:
        pipe = carica_sd_turbo()
        gen_res = 512 if preview_mode else 768
        steps = 2 if preview_mode else 4
        img = pipe(prompt=prompt, width=gen_res, height=gen_res, num_inference_steps=steps, guidance_scale=0.0).images[0].convert("RGBA")

    m = min(img.width, img.height)
    box = ((img.width - m)//2, (img.height - m)//2, (img.width + m)//2, (img.height + m)//2)
    img = img.crop(box).resize((size, size), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    mask = Image.new("L", (size, size), 0)
    md = ImageDraw.Draw(mask)
    pad = max(6, int(size * 0.016))
    if forma == "cerchio":
        md.ellipse([pad, pad, size-pad, size-pad], fill=255)
    else:
        md.rounded_rectangle([pad, pad, size-pad, size-pad], radius=int(size*0.055), fill=255)

    img.putalpha(mask)
    canvas = Image.alpha_composite(canvas, img)
    bd = ImageDraw.Draw(canvas)
    bw = max(4, int(size * 0.011))
    if forma == "cerchio":
        bd.ellipse([pad, pad, size-pad, size-pad], outline=(74, 222, 128, 255), width=bw)
        bd.ellipse([pad+bw, pad+bw, size-pad-bw, size-pad-bw], outline=(255, 255, 255, 230), width=2)
    else:
        bd.rounded_rectangle([pad, pad, size-pad, size-pad], radius=int(size*0.055), outline=(74, 222, 128, 255), width=bw)
    canvas.save(out_png, "PNG")
    return out_png


# --- REMOTION KINETIC TYPOGRAPHY CON DUOTONE TITLE 1 + ALTRI 4 STILI ---
REMOTION_KINETIC_TSX = r"""import React from 'react';
import { AbsoluteFill, useCurrentFrame, useVideoConfig, interpolate, spring } from 'remotion';

interface KineticProps {
  badge: string;
  titolo: string;
  righe: string[];
  modalita: 'KINETIC' | 'IMG';
  cerchioADestra: boolean;
  animTipo: 'DUOTONE' | 'POP' | 'SLIDE' | 'REVEAL' | 'ZOOM';
}

const RenderRigaCinetica: React.FC<{
  testo: string;
  frame: number;
  startFrame: number;
  fps: number;
  fontSize: number;
  animTipo: 'DUOTONE' | 'POP' | 'SLIDE' | 'REVEAL' | 'ZOOM';
  rigaIdx: number;
}> = ({ testo, frame, startFrame, fps, fontSize, animTipo, rigaIdx }) => {
  const prog = spring({ frame: frame - startFrame, fps, config: { damping: 14, stiffness: 120 } });
  const op = interpolate(prog, [0, 0.35], [0, 1], { extrapolateRight: 'clamp' });

  let transformStr = '';
  let clipStr = 'none';

  if (animTipo === 'SLIDE' || animTipo === 'DUOTONE') {
    const dir = rigaIdx % 2 === 0 ? -75 : 75;
    const x = interpolate(prog, [0, 1], [dir, 0]);
    transformStr = `translateX(${x}px)`;
  } else if (animTipo === 'REVEAL') {
    const pct = interpolate(prog, [0, 1], [100, 0]);
    clipStr = `inset(0 ${pct}% 0 0)`;
    transformStr = 'translateY(0px)';
  } else if (animTipo === 'ZOOM') {
    const sc = interpolate(prog, [0, 1], [1.28, 1]);
    transformStr = `scale(${sc})`;
  } else {
    const y = interpolate(prog, [0, 1], [30, 0]);
    transformStr = `translateY(${y}px)`;
  }

  const parti = testo.split(/(\*\*[^*]+\*\*)/g);

  return (
    <div style={{
      opacity: op,
      transform: transformStr,
      clipPath: clipStr,
      display: 'flex',
      flexWrap: 'wrap',
      gap: '10px',
      alignItems: 'center',
      marginBottom: '14px'
    }}>
      {parti.map((parte, idx) => {
        if (parte.startsWith('**') && parte.endsWith('**')) {
          const parola = parte.slice(2, -2);
          const hlProg = spring({ frame: frame - (startFrame + 5), fps, config: { damping: 14, stiffness: 140 } });
          return (
            <span key={idx} style={{
              display: 'inline-block',
              color: '#06140e',
              fontWeight: 900,
              fontSize: `${fontSize + 2}px`,
              padding: '4px 16px',
              borderRadius: '10px',
              backgroundColor: '#4ade80',
              transform: `scale(${interpolate(hlProg, [0, 1], [0.85, 1])})`,
              boxShadow: '0 8px 24px rgba(74, 222, 128, 0.38)'
            }}>
              {parola}
            </span>
          );
        }
        return (
          <span key={idx} style={{
            color: '#ffffff',
            fontWeight: 800,
            fontSize: `${fontSize}px`,
            textShadow: '0 4px 18px rgba(0, 0, 0, 0.75)'
          }}>
            {parte}
          </span>
        );
      })}
    </div>
  );
};

export const KineticOverlay: React.FC<KineticProps> = ({ badge, titolo, righe, modalita, cerchioADestra, animTipo }) => {
  const frame = useCurrentFrame();
  const { fps, durationInFrames, width } = useVideoConfig();
  const s = width / 1920;

  const intro = spring({ frame, fps, config: { damping: 14, stiffness: 105 } });
  const outro = interpolate(frame, [durationInFrames - 8, durationInFrames - 1], [1, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp'
  });
  const op = Math.min(intro, outro);

  if (animTipo === 'DUOTONE' && modalita === 'KINETIC') {
    const wipeLeft = interpolate(intro, [0, 1], [-100, 0]);
    const wipeRight = interpolate(intro, [0, 1], [100, 0]);
    const paroleTitolo = titolo.split(' ');
    const meta = Math.max(1, Math.ceil(paroleTitolo.length / 2));
    const titoloParte1 = paroleTitolo.slice(0, meta).join(' ');
    const titoloParte2 = paroleTitolo.slice(meta).join(' ');

    return (
      <AbsoluteFill style={{
        justifyContent: 'center',
        alignItems: 'center',
        fontFamily: "'Montserrat', 'Segoe UI', Roboto, sans-serif",
        overflow: 'hidden',
        opacity: op
      }}>
        <div style={{
          position: 'absolute',
          top: 0,
          bottom: 0,
          left: 0,
          width: '54%',
          backgroundColor: 'rgba(6, 28, 18, 0.85)',
          transform: `translateX(${wipeLeft}%)`,
          clipPath: 'polygon(0 0, 100% 0, 88% 100%, 0% 100%)'
        }} />

        <div style={{
          position: 'absolute',
          top: 0,
          bottom: 0,
          right: 0,
          width: '54%',
          backgroundColor: 'rgba(22, 163, 74, 0.80)',
          transform: `translateX(${wipeRight}%)`,
          clipPath: 'polygon(12% 0, 100% 0, 100% 100%, 0% 100%)'
        }} />

        <div style={{
          position: 'relative',
          zIndex: 2,
          width: `${1480 * s}px`,
          display: 'flex',
          flexDirection: 'column',
          alignItems: 'center',
          textAlign: 'center'
        }}>
          <div style={{
            backgroundColor: '#06140e',
            color: '#4ade80',
            border: '2px solid #4ade80',
            fontSize: `${Math.max(11, 18 * s)}px`,
            fontWeight: 900,
            letterSpacing: '3px',
            textTransform: 'uppercase',
            padding: `${8 * s}px ${24 * s}px`,
            marginBottom: `${26 * s}px`
          }}>
            {badge}
          </div>

          <div style={{
            display: 'flex',
            flexWrap: 'wrap',
            justifyContent: 'center',
            alignItems: 'center',
            gap: `${16 * s}px`,
            marginBottom: `${32 * s}px`
          }}>
            <span style={{
              backgroundColor: '#ffffff',
              color: '#06140e',
              fontSize: `${Math.max(26, Math.round(64 * s))}px`,
              fontWeight: 900,
              lineHeight: 1.08,
              padding: `${10 * s}px ${26 * s}px`,
              textTransform: 'uppercase',
              boxShadow: '0 12px 30px rgba(0,0,0,0.35)'
            }}>
              {titoloParte1}
            </span>
            {titoloParte2 && (
              <span style={{
                backgroundColor: '#06140e',
                color: '#4ade80',
                fontSize: `${Math.max(26, Math.round(64 * s))}px`,
                fontWeight: 900,
                lineHeight: 1.08,
                padding: `${10 * s}px ${26 * s}px`,
                textTransform: 'uppercase',
                boxShadow: '0 12px 30px rgba(0,0,0,0.35)'
              }}>
                {titoloParte2}
              </span>
            )}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
            {righe.map((r, i) => (
              <RenderRigaCinetica
                key={i}
                testo={r}
                frame={frame}
                startFrame={8 + i * 8}
                fps={fps}
                fontSize={Math.max(18, Math.round(40 * s))}
                animTipo="SLIDE"
                rigaIdx={i}
              />
            ))}
          </div>
        </div>
      </AbsoluteFill>
    );
  }

  const scaleIn = animTipo === 'ZOOM'
    ? interpolate(intro, [0, 1], [1.14, 1])
    : interpolate(intro, [0, 1], [0.93, 1]);

  if (modalita === 'IMG') {
    return (
      <AbsoluteFill style={{
        justifyContent: 'center',
        alignItems: 'center',
        fontFamily: "'Montserrat', 'Segoe UI', Roboto, sans-serif",
        background: 'rgba(6, 14, 11, 0.34)'
      }}>
        <div style={{
          opacity: op,
          transform: `scale(${scaleIn}) translateX(${(cerchioADestra ? -190 : 190) * s}px)`,
          backgroundColor: animTipo === 'DUOTONE' ? 'rgba(6, 28, 18, 0.94)' : 'rgba(11, 19, 17, 0.90)',
          borderLeft: cerchioADestra ? `${Math.max(4, 12 * s)}px solid #4ade80` : '1px solid rgba(255,255,255,0.14)',
          borderRight: !cerchioADestra ? `${Math.max(4, 12 * s)}px solid #4ade80` : '1px solid rgba(255,255,255,0.14)',
          borderRadius: animTipo === 'DUOTONE' ? `${6 * s}px` : `${24 * s}px`,
          padding: `${42 * s}px ${52 * s}px`,
          width: `${960 * s}px`,
          minHeight: `${410 * s}px`,
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'center',
          boxShadow: '0 25px 60px rgba(0,0,0,0.6)'
        }}>
          <div style={{
            alignSelf: 'flex-start',
            backgroundColor: animTipo === 'DUOTONE' ? '#4ade80' : 'rgba(74, 222, 128, 0.16)',
            border: '2px solid #4ade80',
            color: animTipo === 'DUOTONE' ? '#06140e' : '#4ade80',
            fontSize: `${Math.max(10, 16 * s)}px`,
            fontWeight: 900,
            letterSpacing: '2px',
            textTransform: 'uppercase',
            padding: `${6 * s}px ${16 * s}px`,
            borderRadius: `${8 * s}px`,
            marginBottom: `${20 * s}px`
          }}>
            {badge}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column' }}>
            {righe.map((r, i) => (
              <RenderRigaCinetica
                key={i}
                testo={r}
                frame={frame}
                startFrame={5 + i * 7}
                fps={fps}
                fontSize={Math.max(14, Math.round(32 * s))}
                animTipo={animTipo}
                rigaIdx={i}
              />
            ))}
          </div>
        </div>
      </AbsoluteFill>
    );
  }

  return (
    <AbsoluteFill style={{
      justifyContent: 'center',
      alignItems: 'center',
      padding: `${70 * s}px`,
      fontFamily: "'Montserrat', 'Segoe UI', Roboto, sans-serif",
      background: 'radial-gradient(circle, rgba(6,14,11,0.66) 0%, rgba(6,14,11,0.38) 100%)'
    }}>
      <div style={{
        opacity: op,
        transform: `scale(${scaleIn})`,
        maxWidth: `${1360 * s}px`,
        textAlign: 'center',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center'
      }}>
        <div style={{
          backgroundColor: 'rgba(15, 23, 42, 0.90)',
          border: '2px solid #4ade80',
          color: '#4ade80',
          fontSize: `${Math.max(11, 19 * s)}px`,
          fontWeight: 800,
          letterSpacing: '2.5px',
          textTransform: 'uppercase',
          padding: `${8 * s}px ${22 * s}px`,
          borderRadius: '999px',
          marginBottom: `${24 * s}px`
        }}>
          {badge}
        </div>

        <div style={{
          color: '#ffffff',
          fontSize: `${Math.max(24, Math.round(62 * s))}px`,
          fontWeight: 900,
          lineHeight: 1.12,
          marginBottom: `${30 * s}px`,
          textShadow: '0 6px 26px rgba(0,0,0,0.85)'
        }}>
          {titolo}
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center' }}>
          {righe.map((r, i) => (
            <RenderRigaCinetica
              key={i}
              testo={r}
              frame={frame}
              startFrame={6 + i * 8}
              fps={fps}
              fontSize={Math.max(18, Math.round(42 * s))}
              animTipo={animTipo}
              rigaIdx={i}
            />
          ))}
        </div>
      </div>
    </AbsoluteFill>
  );
};
"""


def risolvi_stile_kinetic(scelta_utente, idx):
    if "Duotone" in scelta_utente:
        return "DUOTONE"
    if "Pop" in scelta_utente:
        return "POP"
    if "Slide" in scelta_utente:
        return "SLIDE"
    if "Reveal" in scelta_utente:
        return "REVEAL"
    if "Zoom" in scelta_utente:
        return "ZOOM"
    ciclo = ["DUOTONE", "POP", "SLIDE", "REVEAL", "ZOOM"]
    return ciclo[idx % len(ciclo)]


def render_remotion_kinetic(badge, titolo, righe, durata_sec, modalita, cerchio_destra, anim_tipo, out_webm, W, H, FPS):
    proj_dir = REMOTION_KINETIC_DIR
    tot_frames = max(20, int(round(durata_sec * FPS)))

    with open(os.path.join(proj_dir, "src/index.ts"), "w") as f:
        f.write("import { registerRoot } from 'remotion';\nimport { RemotionRoot } from './Root';\nregisterRoot(RemotionRoot);\n")

    with open(os.path.join(proj_dir, "src/Overlay.tsx"), "w") as f:
        f.write(REMOTION_KINETIC_TSX)

    with open(os.path.join(proj_dir, "src/Root.tsx"), "w") as f:
        f.write(f"""import React from 'react';
import {{ Composition }} from 'remotion';
import {{ KineticOverlay }} from './Overlay';

export const RemotionRoot: React.FC = () => (
  <Composition
    id="KineticScene"
    component={{KineticOverlay}}
    durationInFrames={{{tot_frames}}}
    fps={{{FPS}}}
    width={{{W}}}
    height={{{H}}}
    defaultProps={{{{
      badge: {json.dumps(badge)},
      titolo: {json.dumps(titolo)},
      righe: {json.dumps(righe)},
      modalita: {json.dumps(modalita)},
      cerchioADestra: {'true' if cerchio_destra else 'false'},
      animTipo: {json.dumps(anim_tipo)}
    }}}}
  />
);
""")

    subprocess.run([
        "npx", "remotion", "render", "src/index.ts", "KineticScene", out_webm,
        "--codec=vp9", "--image-format=png", "--pixel-format=yuva420p", "--concurrency=2"
    ], cwd=proj_dir, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out_webm


# --- AVATAR SADTALKER LIP-SYNC (CON PATCH NUMPY 2.0 + AUDIO 16kHz MONO) ---
def genera_avatar_visivo(foto_path, audio_wav, dur_sec, out_mp4, temp_dir, idx, W, H, FPS):
    sadtalker_dir = SADTALKER_DIR
    if os.path.exists(os.path.join(sadtalker_dir, "inference.py")):
        res_dir = os.path.join(temp_dir, f"sadtalker_{idx:03d}")
        os.makedirs(res_dir, exist_ok=True)

        audio_16k = os.path.join(res_dir, "driven_16k.wav")
        subprocess.run([
            "ffmpeg", "-y", "-i", audio_wav, "-ar", "16000", "-ac", "1", audio_16k
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        wrapper_py = os.path.join(res_dir, "run_st_patched.py")
        with open(wrapper_py, "w") as f:
            f.write(
                "import os, sys, numpy as np\n"
                "if not hasattr(np, 'float'): np.float = float\n"
                "if not hasattr(np, 'int'): np.int = int\n"
                "if not hasattr(np, 'bool'): np.bool = bool\n"
                "if not hasattr(np, 'VisibleDeprecationWarning'): np.VisibleDeprecationWarning = DeprecationWarning\n"
                "sys.path.insert(0, SADTALKER_DIR)\n"
                "import runpy\n"
                "runpy.run_path(os.path.join(SADTALKER_DIR, 'inference.py'), run_name='__main__')\n"
            )

        env = os.environ.copy()
        env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
        res = subprocess.run([
            "python", wrapper_py,
            "--driven_audio", audio_16k,
            "--source_image", foto_path,
            "--result_dir", res_dir,
            "--still",
            "--preprocess", "crop",
            "--size", "256"
        ], cwd=sadtalker_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        if res.returncode == 0:
            for root, _, files in os.walk(res_dir):
                for fn in files:
                    if fn.endswith(".mp4"):
                        shutil.copy2(os.path.join(root, fn), out_mp4)
                        return out_mp4, True
        else:
            print(f"⚠️ Errore SadTalker Scena {idx+1}: {res.stderr[-500:]}")

    av_px = int(H * 0.34)
    subprocess.run([
        "ffmpeg", "-y", "-loop", "1", "-i", foto_path, "-t", f"{dur_sec:.2f}",
        "-vf", f"scale={av_px}:{av_px}:force_original_aspect_ratio=increase,crop={av_px}:{av_px},fps={FPS}",
        "-an", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", out_mp4
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out_mp4, False


# --- COMPOSIZIONE SINGOLA SCENA ---
def renderizza_singola_scena(scena, temp_dir, W, H, FPS):
    idx = scena["idx"]
    dur = scena["durata"]
    base_vid = scena["base_vid"]
    audio_wav = scena["audio_wav"]
    cerchio_destra = (idx % 2 == 0)
    out_scena = os.path.join(temp_dir, f"scena_finale_{idx:03d}.mp4")

    kinetic_webm = os.path.join(temp_dir, f"kinetic_{idx:03d}.webm")
    render_remotion_kinetic(
        badge=scena["badge"],
        titolo=scena["titolo"],
        righe=scena["righe_kinetic"],
        durata_sec=dur,
        modalita=scena["tipo"],
        cerchio_destra=cerchio_destra,
        anim_tipo=scena.get("anim_tipo", "DUOTONE"),
        out_webm=kinetic_webm,
        W=W, H=H, FPS=FPS
    )

    inputs = ["-i", base_vid]
    filters = [f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}[v0]"]
    cur_v = "[v0]"
    in_idx = 1

    inputs.extend(["-c:v", "libvpx-vp9", "-i", kinetic_webm])
    filters.append(f"[{in_idx}:v]scale={W}:{H}[kin];{cur_v}[kin]overlay=0:0:shortest=1[v_kin]")
    cur_v = "[v_kin]"
    in_idx += 1

    if scena["tipo"] == "IMG" and file_valido(scena.get("gfx_png")):
        fo = max(dur - 0.4, 0.4)
        c_size = int(H * 0.78)
        gx = int(W * 0.68) if cerchio_destra else int(-c_size * 0.28)
        gy = int((H - c_size) / 2)
        inputs.extend(["-loop", "1", "-i", scena["gfx_png"]])
        filters.append(
            f"[{in_idx}:v]scale={c_size}:{c_size},format=rgba,fade=t=in:st=0.1:d=0.4:alpha=1,fade=t=out:st={fo:.2f}:d=0.4:alpha=1[gfx];"
            f"{cur_v}[gfx]overlay={gx}:{gy}:shortest=1[v_gfx]"
        )
        cur_v = "[v_gfx]"
        in_idx += 1

    mask_png = None
    if scena.get("usa_avatar") and file_valido(scena.get("avatar_mp4")):
        av_size = int(H * 0.32)
        margine = int(H * 0.045)
        mask_png = os.path.join(temp_dir, f"mask_{idx:03d}.png")
        m = Image.new("L", (av_size, av_size), 0)
        ImageDraw.Draw(m).ellipse([4, 4, av_size-4, av_size-4], fill=255)
        m.save(mask_png)
        ax, ay = calcola_coordinate_avatar(base_vid, W, H, av_size, margine)

        inputs.extend(["-i", scena["avatar_mp4"], "-loop", "1", "-i", mask_png])
        filters.append(
            f"[{in_idx}:v]scale={av_size}:{av_size}:force_original_aspect_ratio=increase,crop={av_size}:{av_size},format=rgba[av];"
            f"[{in_idx+1}:v]format=gray[mk];[av][mk]alphamerge[av_m];"
            f"{cur_v}[av_m]overlay={ax}:{ay}:shortest=1[v_av]"
        )
        cur_v = "[v_av]"
        in_idx += 2

    inputs.extend(["-i", audio_wav])
    audio_idx = in_idx

    subprocess.run([
        "ffmpeg", "-y", *inputs,
        "-filter_complex", ";".join(filters),
        "-map", cur_v, "-map", f"{audio_idx}:a:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k", "-shortest",
        out_scena
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    if mask_png and os.path.exists(mask_png):
        os.remove(mask_png)

    scena["video_scena"] = out_scena
    return out_scena


def normalizza_clip_intro_outro(src_path, out_path, W, H, FPS):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type", "-of", "csv=p=0", src_path],
        capture_output=True, text=True
    )
    ha_audio = "audio" in probe.stdout
    if ha_audio:
        cmd = [
            "ffmpeg", "-y", "-i", src_path,
            "-vf", f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={FPS}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k", out_path
        ]
    else:
        dur = max(1.0, ottieni_durata(src_path))
        cmd = [
            "ffmpeg", "-y", "-i", src_path, "-f", "lavfi", "-t", f"{dur:.2f}", "-i", "anullsrc=r=44100:cl=stereo",
            "-vf", f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={FPS}",
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k", "-shortest", out_path
        ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out_path


def assembla_master_finale(stato_progetto, musica_path, vol_musica_pct, drive_out):
    temp_dir = stato_progetto["temp_dir"]
    scene = stato_progetto["scene"]
    W, H, FPS = stato_progetto["W"], stato_progetto["H"], stato_progetto["FPS"]

    concat_corpo_txt = os.path.join(temp_dir, "concat_corpo.txt")
    with open(concat_corpo_txt, "w") as f:
        for s in scene:
            f.write(f"file '{s['video_scena']}'\n")

    corpo_raw = os.path.join(temp_dir, "corpo_raw.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_corpo_txt,
        "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k", corpo_raw
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    corpo_con_musica = os.path.join(temp_dir, "corpo_con_musica.mp4")
    mus_p = estrai_path_gradio(musica_path)
    if file_valido(mus_p):
        dur_corpo = ottieni_durata(corpo_raw)
        vol = float(vol_musica_pct) / 100.0
        subprocess.run([
            "ffmpeg", "-y",
            "-i", corpo_raw,
            "-stream_loop", "-1", "-i", mus_p,
            "-t", f"{dur_corpo:.2f}",
            "-filter_complex",
            f"[1:a]volume={vol:.2f},afade=t=in:st=0:d=1.5,afade=t=out:st={max(0.5, dur_corpo-2.0):.2f}:d=2.0[mus];"
            f"[0:a][mus]amix=inputs=2:duration=first:normalize=0[aout]",
            "-map", "0:v:0", "-map", "[aout]",
            "-c:v", "copy", "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k",
            corpo_con_musica
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    else:
        shutil.copy2(corpo_raw, corpo_con_musica)

    lista_finale = []
    intro_p = estrai_path_gradio(stato_progetto.get("intro_vid"))
    if file_valido(intro_p):
        intro_norm = os.path.join(temp_dir, "intro_norm.mp4")
        normalizza_clip_intro_outro(intro_p, intro_norm, W, H, FPS)
        lista_finale.append(intro_norm)

    lista_finale.append(corpo_con_musica)

    outro_p = estrai_path_gradio(stato_progetto.get("outro_vid"))
    if file_valido(outro_p):
        outro_norm = os.path.join(temp_dir, "outro_norm.mp4")
        normalizza_clip_intro_outro(outro_p, outro_norm, W, H, FPS)
        lista_finale.append(outro_norm)

    os.makedirs(drive_out, exist_ok=True)
    tag_qual = "PREVIEW" if stato_progetto.get("preview_mode") else "HD"
    out_finale = os.path.join(drive_out, f"Video_CIA_Marche_{tag_qual}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4")

    if len(lista_finale) == 1:
        shutil.copy2(lista_finale[0], out_finale)
    else:
        concat_master_txt = os.path.join(temp_dir, "concat_master.txt")
        with open(concat_master_txt, "w") as f:
            for p in lista_finale:
                f.write(f"file '{p}'\n")
        subprocess.run([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_master_txt,
            "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-ar", "44100", "-ac", "2", "-b:a", "192k", out_finale
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    return out_finale


# --- PIPELINE PRINCIPALE (TAB 2) ---
def elabora_video_completo(
    copione_pianificato,
    badge_globale,
    stile_kinetic_scelto,
    modalita_qualita,
    durata_target_sec,
    intro_vid_file,
    video_base_files,
    outro_vid_file,
    stile_grafico,
    modello_img_label,
    modello_or,
    tipo_voce,
    voce_edge_label,
    drive_out,
    foto_avatar_path,
    musica_file,
    vol_musica
):
    logs = []
    def push(m):
        logs.append(log_riga(m))
        return "\n".join(logs)

    if not copione_pianificato or not copione_pianificato.strip():
        yield push("❌ Inserisci o pianifica prima il copione!"), None, None, gr.update()
        return

    raw_list = video_base_files if isinstance(video_base_files, list) else ([video_base_files] if video_base_files else [])
    video_paths = [estrai_path_gradio(v) for v in raw_list if file_valido(v)]
    if not video_paths:
        yield push("❌ Carica almeno un video di sfondo valido!"), None, None, gr.update()
        return

    preview_mode = "Preview" in modalita_qualita
    W, H, FPS = (854, 480, 15) if preview_mode else (1920, 1080, 25)

    temp_dir = tempfile.mkdtemp(prefix="cia_v12_")
    blocchi = [b.strip() for b in re.split(r'\n?\s*---+\s*\n?', copione_pianificato.strip()) if b.strip()]

    yield push(f"⚙️ Modalità: {modalita_qualita} | Kinetic: {stile_kinetic_scelto}"), None, None, gr.update()
    yield push(f"🔍 Indicizzazione semantica di TUTTI i {len(video_paths)} video allegati con SigLIP..."), None, None, gr.update()
    catalogo_siglip = indicizza_tutti_video_siglip(video_paths)
    yield push(f"✅ Indicizzate {len(catalogo_siglip)} inquadrature totali distribuite su {len(video_paths)} video."), None, None, gr.update()

    rate_edge = "-2%"
    if durata_target_sec and durata_target_sec >= 15 and tipo_voce == "Edge-TTS (Veloce)":
        parole_tot = sum(len(b.split()) for b in blocchi)
        stima_sec = (parole_tot / 2.3) + (len(blocchi) * 0.4)
        rapp = stima_sec / float(durata_target_sec)
        pct = max(-20, min(30, int(round((rapp - 1.0) * 100))))
        rate_edge = f"{pct:+d}%"

    usa_avatar = file_valido(foto_avatar_path)
    scene_dati = []

    for idx, b in enumerate(blocchi):
        righe = [r.strip() for r in b.splitlines() if r.strip()]
        prima = righe[0]
        m_kin = re.match(r'^\[KINETIC:\s*(.+?)\]$', prima, flags=re.IGNORECASE)
        m_img = re.match(r'^\[IMG:\s*(.+?)\]$', prima, flags=re.IGNORECASE)

        if m_kin:
            tipo = "KINETIC"
            tag_val = m_kin.group(1).strip()
            parlato = " ".join(righe[1:]).strip() or tag_val
        elif m_img:
            tipo = "IMG"
            tag_val = m_img.group(1).strip()
            parlato = " ".join(righe[1:]).strip() or tag_val
        else:
            tipo = "KINETIC"
            tag_val = f"Focus {idx + 1:02d}"
            parlato = " ".join(righe).strip()

        yield push(f"🎙️ Audio integrale [{idx+1}/{len(blocchi)}] ({len(parlato.split())} parole)..."), None, None, gr.update()
        audio_wav = os.path.join(temp_dir, f"audio_{idx:03d}.wav")
        testo_tts = parlato.replace("SRB01", "S R B zero uno").replace("CSR", "C S R").replace("AGEA", "Agèa")

        if tipo_voce == "Voce Clonata (XTTS-v2)":
            campione = os.path.join(drive_out, "voce_avatar_ufficiale.wav")
            if not file_valido(campione):
                yield push("❌ Campione voce clonata non trovato su Drive! Crealo nella Tab 1 o usa Edge-TTS."), None, None, gr.update()
                return
            genera_voce_clonata(testo_tts, campione, audio_wav)
        else:
            mp3_tmp = os.path.join(temp_dir, f"audio_{idx:03d}.mp3")
            voce_id = VOCI_EDGE[voce_edge_label]
            edge_ok = False
            for _ in range(2):
                try:
                    asyncio.run(edge_tts.Communicate(testo_tts, voce_id, rate=rate_edge).save(mp3_tmp))
                    if file_valido(mp3_tmp):
                        edge_ok = True
                        break
                except Exception:
                    pass
            if not edge_ok:
                from gtts import gTTS
                yield push("⚠️ Edge-TTS limitato su Colab, uso voce alternativa Google IT..."), None, None, gr.update()
                gTTS(text=testo_tts, lang="it", slow=False).save(mp3_tmp)

            subprocess.run(["ffmpeg", "-y", "-i", mp3_tmp, "-ar", "44100", "-ac", "2", audio_wav],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        dur = ottieni_durata(audio_wav) + 0.35

        righe_kin, queries_vid = estrai_dettagli_scena_ai(tipo, tag_val, parlato, modello_or)
        anim_tipo = risolvi_stile_kinetic(stile_kinetic_scelto, idx)

        yield push(f"🎞️ Mix Multi-Video SigLIP & Slow Motion [{idx+1}/{len(blocchi)}]..."), None, None, gr.update()
        base_seg = crea_spezzone_video_bilanciato(catalogo_siglip, len(video_paths), queries_vid, dur, temp_dir, idx, W, H, FPS)

        gfx_png = None
        if tipo == "IMG":
            yield push(f"🎨 Generazione Immagine ({modello_img_label.split('(')[0].strip()}) [{idx+1}/{len(blocchi)}]..."), None, None, gr.update()
            gfx_png = os.path.join(temp_dir, f"gfx_{idx:03d}.png")
            c_px = int(H * 0.78)
            genera_grafica_incorniciata(tag_val, stile_grafico, gfx_png, modello_img_label, forma="cerchio", size=c_px, preview_mode=preview_mode)

        avatar_mp4 = None
        if usa_avatar:
            yield push(f"🗣️ Animazione Labiale Avatar SadTalker [{idx+1}/{len(blocchi)}]..."), None, None, gr.update()
            avatar_mp4, lip_ok = genera_avatar_visivo(estrai_path_gradio(foto_avatar_path), audio_wav, dur, os.path.join(temp_dir, f"avatar_{idx:03d}.mp4"), temp_dir, idx, W, H, FPS)
            if lip_ok and idx == 0:
                yield push("✅ Lip-sync SadTalker attivo e funzionante!"), None, None, gr.update()
            elif not lip_ok and idx == 0:
                yield push("⚠️ Lip-sync SadTalker non attivo (verifica Cella 1 o primo piano frontale): uso avatar statico."), None, None, gr.update()

        scena_obj = {
            "idx": idx,
            "tipo": tipo,
            "anim_tipo": anim_tipo,
            "badge": badge_globale or "Regione Marche • CSR 2023–2027",
            "titolo": tag_val,
            "parlato": parlato,
            "righe_kinetic": righe_kin,
            "prompt_img": tag_val if tipo == "IMG" else "",
            "stile_grafico": stile_grafico,
            "modello_img_label": modello_img_label,
            "durata": dur,
            "base_vid": base_seg,
            "audio_wav": audio_wav,
            "gfx_png": gfx_png,
            "avatar_mp4": avatar_mp4,
            "usa_avatar": usa_avatar
        }

        yield push(f"✨ Rendering Remotion ({anim_tipo}) & Compositing [{idx+1}/{len(blocchi)}]..."), None, None, gr.update()
        renderizza_singola_scena(scena_obj, temp_dir, W, H, FPS)
        scene_dati.append(scena_obj)

    stato_progetto = {
        "temp_dir": temp_dir,
        "drive_out": drive_out,
        "intro_vid": intro_vid_file,
        "outro_vid": outro_vid_file,
        "musica_file": musica_file,
        "vol_musica": vol_musica,
        "preview_mode": preview_mode,
        "W": W, "H": H, "FPS": FPS,
        "scene": scene_dati
    }

    yield push("🎵 Sincronizzazione audio post-Intro / pre-Outro e creazione MP4 finale..."), None, stato_progetto, gr.update()
    video_finale = assembla_master_finale(stato_progetto, musica_file, vol_musica, drive_out)
    scelte_rev = [f"Scena {s['idx']+1:02d} [{s['tipo']} - {s['anim_tipo']}] - {s['titolo']}" for s in scene_dati]

    yield push(f"✅ COMPLETATO! File salvato in: {video_finale}"), video_finale, stato_progetto, gr.update(choices=scelte_rev, value=scelte_rev[0])


# --- TAB 3: REVISIONE E CAMBIO IMMAGINI / TESTI / ANIMAZIONE CINETICA ---
def carica_dettagli_scena(scelta_label, stato_progetto):
    if not stato_progetto or not scelta_label:
        return None, "", "", "", "DUOTONE"
    idx = int(scelta_label.split()[1]) - 1
    s = stato_progetto["scene"][idx]
    img_prev = s["gfx_png"] if (s["tipo"] == "IMG" and file_valido(s.get("gfx_png"))) else None
    righe_txt = "\n".join(s.get("righe_kinetic", []))
    return img_prev, s.get("prompt_img", ""), s.get("titolo", ""), righe_txt, s.get("anim_tipo", "DUOTONE")


def rigenera_singola_scena(scelta_label, nuovo_prompt_img, nuovo_titolo_kin, nuove_righe_kin, nuova_anim_tipo, stato_progetto):
    if not stato_progetto or not scelta_label:
        return "❌ Genera prima il video nella Tab 2!", None, None, stato_progetto

    idx = int(scelta_label.split()[1]) - 1
    s = stato_progetto["scene"][idx]
    temp_dir = stato_progetto["temp_dir"]
    W, H, FPS = stato_progetto["W"], stato_progetto["H"], stato_progetto["FPS"]

    s["anim_tipo"] = nuova_anim_tipo or s.get("anim_tipo", "DUOTONE")

    if s["tipo"] == "IMG":
        s["prompt_img"] = nuovo_prompt_img.strip() or s["prompt_img"]
        s["titolo"] = s["prompt_img"]
        gfx_png = os.path.join(temp_dir, f"gfx_{idx:03d}_rev.png")
        c_px = int(H * 0.78)
        genera_grafica_incorniciata(
            s["prompt_img"], s["stile_grafico"], gfx_png, s["modello_img_label"],
            forma="cerchio", size=c_px, preview_mode=stato_progetto.get("preview_mode", False)
        )
        s["gfx_png"] = gfx_png
    else:
        s["titolo"] = nuovo_titolo_kin.strip() or s["titolo"]

    righe = [r.strip() for r in nuove_righe_kin.splitlines() if r.strip()]
    if righe:
        s["righe_kinetic"] = righe

    renderizza_singola_scena(s, temp_dir, W, H, FPS)
    nuovo_master = assembla_master_finale(
        stato_progetto,
        stato_progetto["musica_file"],
        stato_progetto["vol_musica"],
        stato_progetto["drive_out"]
    )
    img_prev = s["gfx_png"] if (s["tipo"] == "IMG" and file_valido(s.get("gfx_png"))) else None
    return f"✅ Scena {idx+1:02d} aggiornata ({s['anim_tipo']}) e video ricomposto!", img_prev, nuovo_master, stato_progetto


# --- INTERFACCIA GRADIO CON LE 3 TAB ---
with gr.Blocks(title="Studio Video CIA Marche v12") as app:
    stato_proj = gr.State(None)

    gr.Markdown("# ✨ Studio Video CIA Marche v12 (Lip-Sync SadTalker + Audio Sync Intro/Outro + DUOTONE + Mix Multi-Video)")

    with gr.Tabs():
        with gr.Tab("🎙️ 1. Crea Voce Avatar (XTTS-v2)"):
            gr.Markdown("Carica un campione pulito della tua voce (10–20 secondi senza rumori di fondo) per clonarla e salvarla su Drive.")
            with gr.Row():
                with gr.Column():
                    campione_in = gr.Audio(label="Campione vocale originale (.wav / .mp3)", type="filepath")
                    frase_test_in = gr.Textbox(
                        label="Frase di prova per verificare la clonazione",
                        value="Buongiorno, benvenuti negli approfondimenti informativi di CIA Marche dedicati allo sviluppo rurale."
                    )
                    drive_out_t1 = gr.Textbox(label="Cartella salvataggio", value=OUT_DIR)
                    btn_clona = gr.Button("🎙️ Salva Voce su Drive e Genera Test", variant="primary")
                with gr.Column():
                    esito_clona = gr.Textbox(label="Stato clonazione", interactive=False, lines=3)
                    audio_test_out = gr.Audio(label="Ascolta la tua voce clonata", type="filepath")

            btn_clona.click(
                fn=salva_e_testa_voce_avatar,
                inputs=[campione_in, frase_test_in, drive_out_t1],
                outputs=[esito_clona, audio_test_out]
            )

        with gr.Tab("🎬 2. Pianifica & Genera Video"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 1. Copione Completo & Regia AI")
                    with gr.Row():
                        modello_or_in = gr.Dropdown(
                            label="Modello Regista AI (Testo - Qualità/Prezzo)",
                            choices=OR_TEXT_MODELS,
                            value="deepseek/deepseek-v4.1-flash"
                        )
                        stile_kinetic_in = gr.Dropdown(
                            label="Animazione Kinetic Typography",
                            choices=STILI_KINETIC,
                            value="Mix Automatico (Alterna tutti gli stili)"
                        )
                    with gr.Row():
                        modalita_qual_in = gr.Radio(
                            label="Risoluzione e Velocità",
                            choices=["⚡ Preview Veloce (480p - 15fps)", "🎬 Qualità Finale (1080p Full HD)"],
                            value="⚡ Preview Veloce (480p - 15fps)"
                        )
                        durata_target_in = gr.Slider(
                            label="Durata target video (sec) — 0 = naturale",
                            minimum=0, maximum=300, step=5, value=0
                        )
                    badge_in = gr.Textbox(
                        label="Etichetta / Ente in alto",
                        value="Regione Marche • CSR 2023–2027"
                    )
                    copione_in = gr.Textbox(
                        label="Copione (il narratore legge TUTTO il testo qui sotto; i tag [KINETIC] / [IMG] comandano solo la grafica)",
                        value=TESTO_DEFAULT,
                        lines=14
                    )
                    btn_pianifica = gr.Button("✨ Aggiungi Tag Regia AI senza tagliare il testo", variant="secondary")
                    stato_pianifica = gr.Textbox(label="Esito pianificazione AI", interactive=False, lines=2)

                with gr.Column(scale=1):
                    gr.Markdown("### 2. Video Intro/Outro, Scene Sorgente (SigLIP), Immagini e Audio")
                    with gr.Row():
                        intro_vid_in = gr.File(
                            label="Video Introduttivo / Sigla Iniziale (audio originale intatto)",
                            file_count="single",
                            file_types=["video"]
                        )
                        outro_vid_in = gr.File(
                            label="Video Finale / Sigla di Chiusura (audio originale intatto)",
                            file_count="single",
                            file_types=["video"]
                        )
                    video_base_in = gr.File(
                        label="Video sorgente di sfondo (.mp4 / .mov / .webm) — mixati tutti con SigLIP",
                        file_count="multiple",
                        file_types=["video"]
                    )
                    with gr.Row():
                        modello_img_in = gr.Dropdown(
                            label="Modello Immagini AI (Miglior Qualità/Prezzo)",
                            choices=list(OR_IMAGE_MODELS.keys()),
                            value="Nano Banana 2 Lite ($1.50/1M - Miglior Qualità/Prezzo)"
                        )
                        stile_graf_in = gr.Dropdown(
                            label="Stile Visivo Immagini",
                            choices=list(STILI_GRAFICI.keys()),
                            value="Fotografia Documentaristica"
                        )
                    with gr.Row():
                        tipo_voce_in = gr.Radio(
                            label="Motore Vocale",
                            choices=["Edge-TTS (Veloce)", "Voce Clonata (XTTS-v2)"],
                            value="Edge-TTS (Veloce)"
                        )
                        voce_edge_in = gr.Dropdown(
                            label="Voce Edge-TTS",
                            choices=list(VOCI_EDGE.keys()),
                            value="Giuseppe (Maschile - Caldo e Autorevole)"
                        )
                    with gr.Row():
                        foto_avatar_in = gr.Image(
                            label="Foto Avatar frontale (SadTalker muove le labbra a tempo)",
                            type="filepath",
                            height=140
                        )
                        musica_in = gr.File(
                            label="Musica di sottofondo (parte dopo l'Intro e finisce prima dell'Outro)",
                            file_count="single",
                            file_types=["audio"]
                        )
                    with gr.Row():
                        vol_mus_in = gr.Slider(label="Volume Musica (%)", minimum=0, maximum=35, step=1, value=14)
                        drive_out_t2 = gr.Textbox(label="Cartella Output", value=OUT_DIR)

                    btn_genera_video = gr.Button("🚀 Genera Video (Preview o Full HD)", variant="primary")

            with gr.Row():
                log_out = gr.Textbox(label="Log di produzione in tempo reale", lines=9, interactive=False)
                video_finale_out = gr.Video(label="Anteprima Video Finale MP4")

            btn_pianifica.click(
                fn=pianifica_copione_con_ia,
                inputs=[copione_in, modello_or_in],
                outputs=[copione_in, stato_pianifica]
            )

        with gr.Tab("🛠️ 3. Revisione & Cambio Immagini"):
            gr.Markdown("Seleziona una singola scena per cambiare l'immagine, l'animazione Kinetic (`DUOTONE`, `POP`, `SLIDE`, `REVEAL`, `ZOOM`) o le parole evidenziate (`**parola**`).")
            with gr.Row():
                with gr.Column(scale=1):
                    selettore_scena = gr.Dropdown(label="Seleziona Scena da modificare", choices=[])
                    anim_rev = gr.Radio(
                        label="Tipo Animazione Kinetic della Scena",
                        choices=["DUOTONE", "POP", "SLIDE", "REVEAL", "ZOOM"],
                        value="DUOTONE"
                    )
                    prompt_img_rev = gr.Textbox(label="Prompt Immagine (per scene [IMG])", lines=2)
                    titolo_kin_rev = gr.Textbox(label="Titolo Grande (per scene [KINETIC])")
                    righe_kin_rev = gr.Textbox(
                        label="Righe Testo Cinetico / Card (usa **parola** per evidenziare in verde)",
                        lines=4
                    )
                    btn_aggiorna_scena = gr.Button("🔄 Rigenera Scena e Ricomponi Video Finale", variant="primary")
                    stato_rev = gr.Textbox(label="Stato revisione", interactive=False, lines=2)

                with gr.Column(scale=1):
                    img_preview_rev = gr.Image(label="Anteprima Immagine della Scena", type="filepath", height=320)
                    video_rev_out = gr.Video(label="Video Finale Aggiornato")

            btn_genera_video.click(
                fn=elabora_video_completo,
                inputs=[
                    copione_in, badge_in, stile_kinetic_in, modalita_qual_in, durata_target_in,
                    intro_vid_in, video_base_in, outro_vid_in,
                    stile_graf_in, modello_img_in, modello_or_in,
                    tipo_voce_in, voce_edge_in, drive_out_t2,
                    foto_avatar_in, musica_in, vol_mus_in
                ],
                outputs=[log_out, video_finale_out, stato_proj, selettore_scena]
            )

            selettore_scena.change(
                fn=carica_dettagli_scena,
                inputs=[selettore_scena, stato_proj],
                outputs=[img_preview_rev, prompt_img_rev, titolo_kin_rev, righe_kin_rev, anim_rev]
            )

            btn_aggiorna_scena.click(
                fn=rigenera_singola_scena,
                inputs=[selettore_scena, prompt_img_rev, titolo_kin_rev, righe_kin_rev, anim_rev, stato_proj],
                outputs=[stato_rev, img_preview_rev, video_rev_out, stato_proj]
            )

app.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "8080")), debug=True, theme=gr.themes.Soft())
