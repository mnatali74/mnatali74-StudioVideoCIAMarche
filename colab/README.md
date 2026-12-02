# 🎬 Studio Video CIA Marche v12 — Colab

Pipeline editoriale completa su Google Colab: copione italiano → regia AI con tag
`[KINETIC:…]` / `[IMG:…]` → TTS (Edge-TTS / XTTS-v2) → ricerca B-roll semantica SigLIP
nei video caricati → grafica Nano Banana / SDXL-Turbo → kinetic typography Remotion →
lip-sync SadTalker → composizione ffmpeg. UI Gradio con 3 tab.

## Contenuto

| File | Descrizione |
|---|---|
| `cella1_installazione.py` | Cella 1 — install ambiente + setup Remotion + clone SadTalker + patch NumPy 2.x / Py 3.13 |
| `cella2_studio.py` | Cella 2 — Studio Video CIA Marche v12 (SigLIP + OpenRouter + Kinetic DUOTONE + SadTalker + 3 tab Gradio) |

## Setup

1. Apri un notebook Colab (runtime **GPU** consigliato, L4/T4).
2. Secrets (icona chiave a sinistra): `OPENROUTER_API_KEY`.
3. Incolla `cella1_installazione.py` in una cella e eseguila (5–8 min).
4. Incolla `cella2_studio.py` in una seconda cella ed eseguila: si apre la UI Gradio.

⚠️ **Da correggere prima della prima run** (vedi PR di review):

- **B1** — manca l'install del pacchetto TTS per XTTS-v2: aggiungere in Cella 1
  `%pip install -q coqui-tts` (il pacchetto originale `TTS` non supporta Python 3.13).
- **B2** — Drive non montato: i default di output `/content/drive/MyDrive/...` creano
  cartelle *locali finte*. Aggiungere in Cella 1
  `from google.colab import drive; drive.mount('/content/drive')`.
- **B3** — `zoompan` con `d={n_frames}` su input video duplica ogni frame d volte
  (~70 min di B-roll per una scena da 10 s): usare `d=1` e `in` invece di `on`.

Nota licenza: `stabilityai/sdxl-turbo` ha licenza **SAI NC (non commerciale)**.
