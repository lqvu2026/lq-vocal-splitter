# LQ Vocal Splitter (v1.0)

Splits an MP3 into instrumental and vocals entirely in the browser. Computers use the
UVR-MDX-NET Inst HQ 3 AI model; phones and tablets use the lighter UVR-MDX-NET 3. No server, account, card or passcode.
The second track is the original mix minus the one the AI estimates.

## Publish on GitHub Pages
1. In your repository, upload `index.html`, `style.css`, `app.js`, `zip.js`, `worker.js`, `dsp.js` and `README.md`
   (replace the old ones).
2. Delete `modal_app.py` and `.github/workflows/deploy.yml` if you added them.
3. Wait 1-2 minutes, then reload the page. It should say Version 1.0.

## Credits
Model: Ultimate Vocal Remover team (Anjok07, aufr33 and contributors).
Runtime: ONNX Runtime Web. MP3 encoder: lamejs (LGPL).

## Files
`index.html` page, `style.css` look, `app.js` upload and players, `worker.js` AI separation,
`dsp.js` audio transforms, `zip.js` Download Both.
