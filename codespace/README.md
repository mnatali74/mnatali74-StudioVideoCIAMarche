# Studio Video CIA Marche v12 — GitHub Codespace

Versione dello Studio (da `colab/cella2_studio.py`) adattata per girare in un
**GitHub Codespace**, senza nulla di specifico di Colab.

## Differenze rispetto alla versione Colab

| Colab | Codespace |
|---|---|
| API key da Secret Colab (`userdata`) | Variabile d'ambiente `OPENROUTER_API_KEY` |
| Output su `/content/drive/MyDrive/CIA_Video_Studio` | Cartella locale `CIA_Video_Studio/` (override: `OUT_DIR`) |
| `/content/remotion-kinetic`, `/content/SadTalker` | Accanto allo script (override: `REMOTION_KINETIC_DIR`, `SADTALKER_DIR`) |
| URL pubblico `gradio.live` | Porta 8080 forwardata dal Codespace (override: `PORT`) |
| — | **Fix B3 incluso**: `zoompan` con `d=1` e `in` al posto di `on` (prima ogni frame veniva duplicato `n_frames` volte: ore di B-roll per una scena) |

SadTalker e XTTS restano **opzionali** (su Codespace non c'è GPU: la clonazione
voce e il lip-sync sono lenti); senza di essi l'app usa Edge-TTS/gTTS e avatar
statico.

## Installazione

1. Crea il Codespace dal repo (macchina standard, minimo 4 core/8 GB RAM
   consigliati).
2. Nel terminale del Codespace:

   ```bash
   bash codespace/setup.sh
   ```

   Installa: ffmpeg, torch (build CPU), Gradio, SigLIP/diffusers, Remotion.
   Opzionale lip-sync SadTalker: `SADTALKER=1 bash codespace/setup.sh`
   (sperimentale su Python 3.13: se fallisce l'app continua con l'avatar statico).

3. Aggiungi l'API key ai **secrets del Codespace**
   (`Settings` del Codespace → `Secrets` → `OPENROUTER_API_KEY`), oppure
   esportala nella sessione:

   ```bash
   export OPENROUTER_API_KEY=sk-or-...
   ```

## Avvio

```bash
bash codespace/run.sh
```

Quando Gradio è pronto, il Codespace propone di aprire la porta **8080** nel
browser (icona "Ports" in basso). I video finiti sono in `CIA_Video_Studio/`.

## Nota licenza

Il fallback immagini locale SDXL-Turbo (`stabilityai/sdxl-turbo`) ha licenza
**SAI NC (non commerciale)**: per uso commerciale di CIA Marche genera le
immagini con i modelli OpenRouter (Nano Banana) e ignora il fallback locale.
