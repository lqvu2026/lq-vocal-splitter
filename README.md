# LQ Vocal Splitter (v0.3, separation test)

Splits an MP3 into instrumental and vocals with the UVR-MDX-NET Inst HQ 3 AI model,
entirely in the browser. No server, account, card or passcode.
Vocals = original mix minus the AI-estimated instrumental.

## Publish on GitHub Pages
1. In your repository, upload `index.html`, `worker.js`, `dsp.js` and `README.md`
   (replace the old ones).
2. Delete `modal_app.py` and `.github/workflows/deploy.yml` if you added them.
3. Wait 1-2 minutes, then reload the page. It should say Version 0.3.

## Credits
Model: Ultimate Vocal Remover team (Anjok07, aufr33 and contributors).
Runtime: ONNX Runtime Web. MP3 encoder: lamejs (LGPL).
