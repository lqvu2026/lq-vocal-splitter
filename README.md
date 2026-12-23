# LQ Vocal Splitter (v0.2, separation test)

`index.html` runs on GitHub Pages. `modal_app.py` runs Demucs (htdemucs_ft vocal model)
on a Modal GPU. The instrumental is the original mix minus the AI-estimated vocals.
All of the setup below can be done in a browser.

## 1. Modal (the server)
1. Sign up at modal.com. A payment method may be needed for the full free credit.
2. Set a low spending limit in the workspace billing settings.
3. Secrets > create a custom secret named `vocal-splitter` with:
   - `APP_PASSCODE` = a long passcode you choose
   - `ALLOWED_ORIGIN` = `https://YOURNAME.github.io` (optional, no trailing slash)
4. Settings > API Tokens > create a token. Keep the token ID and secret.

## 2. GitHub
1. Create a NEW repository, for example `vocal-splitter`. Do not reuse another app's.
2. Settings > Secrets and variables > Actions: add `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET`.
3. Add `index.html`, `modal_app.py`, `README.md`.
4. Add file > Create new file, name it exactly `.github/workflows/deploy.yml`, paste its content.
5. Actions tab > "Deploy server to Modal" > Run workflow. The first build takes several minutes.
6. In the run log (or the Modal dashboard) copy the web address ending in `.modal.run`.
7. Settings > Pages > Deploy from a branch > `main`, `/ (root)`.

## 3. Test
Open the Pages address, enter the server address and passcode, choose a song.

Never put the passcode or Modal tokens in any file in the repository.
