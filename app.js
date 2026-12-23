import {makeZip} from "./zip.js";

const $ = id => document.getElementById(id);
const FLAG = "lq-vs-running";
const MAX_BYTES = 50 * 1048576;
// iPads report themselves as Macs, so also look for a touch screen.
const PHONE = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent) ||
  (/Macintosh/.test(navigator.userAgent) && navigator.maxTouchPoints > 1);

let file = null, worker = null, lock = null, context = null, zipUrl = null;

const clock = s => isFinite(s) ? `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}` : "0:00";
const say = text => { $("message").textContent = text; };

/* ---------- players ---------- */

class Track {
  constructor(id, title, stem) {
    const root = this.root = $(id);
    this.stem = stem; // stems can play together; the original always plays alone
    root.innerHTML = `<h2>${title}</h2>
      ${stem ? '<canvas aria-hidden="true"></canvas>' : ""}
      <input class="seek" type="range" min="0" max="1000" value="0" aria-label="${title} timeline">
      <div class="row"><button class="play">Play</button>
        <label class="volume">Volume <input type="range" min="0" max="1" step="0.01" value="1"></label>
        <span class="time">0:00 / 0:00</span></div>
      ${stem ? '<div class="row"><a class="button">Download MP3</a></div>' : ""}`;
    this.audio = new Audio();
    this.audio.preload = "metadata";
    this.button = root.querySelector(".play");
    this.seek = root.querySelector(".seek");
    this.canvas = root.querySelector("canvas");
    this.gain = null;
    this.level = 1;
    this.button.onclick = () => this.audio.paused ? play(this) : pause(this);
    this.seek.oninput = () => jump(this, this.seek.value / 1000);
    root.querySelector(".volume input").oninput = e => {
      this.level = +e.target.value;
      if (this.gain) this.gain.gain.value = this.level;
      else this.audio.volume = this.level;
    };
    this.canvas?.addEventListener("click", e => {
      const box = this.canvas.getBoundingClientRect();
      jump(this, (e.clientX - box.left) / box.width);
    });
    for (const name of ["timeupdate", "loadedmetadata", "durationchange"])
      this.audio.addEventListener(name, () => this.update());
    this.audio.addEventListener("play", () => { this.button.textContent = "Pause"; });
    this.audio.addEventListener("pause", () => { this.button.textContent = "Play"; });
  }

  load(blob, peaks, name) {
    this.clear();
    this.url = URL.createObjectURL(blob);
    this.audio.src = this.url;
    this.peaks = peaks;
    if (name) Object.assign(this.root.querySelector("a"), {href: this.url, download: name});
  }

  clear() {
    this.audio.pause();
    this.audio.removeAttribute("src");
    this.audio.load();
    if (this.url) URL.revokeObjectURL(this.url);
    this.url = null;
  }

  // iPhone ignores audio.volume, so volume goes through a Web Audio gain node.
  connect() {
    if (this.gain || !context) return;
    this.gain = context.createGain();
    this.gain.gain.value = this.level;
    context.createMediaElementSource(this.audio).connect(this.gain).connect(context.destination);
    this.audio.volume = 1;
  }

  update() {
    const {currentTime, duration} = this.audio;
    const part = duration ? currentTime / duration : 0;
    this.seek.value = part * 1000;
    this.root.querySelector(".time").textContent = `${clock(currentTime)} / ${clock(duration)}`;
    this.draw(part);
  }

  draw(part = 0) {
    if (!this.canvas || !this.peaks || !this.canvas.clientWidth) return;
    const ratio = devicePixelRatio || 1, w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    this.canvas.width = w * ratio;
    this.canvas.height = h * ratio;
    const g = this.canvas.getContext("2d");
    g.scale(ratio, ratio);
    const color = getComputedStyle(this.root).getPropertyValue("--c");
    const bars = Math.floor(w / 3);
    for (let i = 0; i < bars; i++) {
      let peak = 0;
      const from = Math.floor(i * this.peaks.length / bars);
      const to = Math.max(from + 1, Math.floor((i + 1) * this.peaks.length / bars));
      for (let j = from; j < to; j++) peak = Math.max(peak, this.peaks[j]);
      const size = Math.max(1, peak * h);
      g.globalAlpha = i / bars < part ? 1 : 0.45;
      g.fillStyle = color;
      g.fillRect(i * 3, (h - size) / 2, 2, size);
    }
  }
}

const original = new Track("original", "Original song", false);
const instrumental = new Track("instrumental", "Instrumental (Music)", true);
const vocals = new Track("vocals", "Vocals (Acapella)", true);
const stems = [instrumental, vocals];
const tracks = [original, ...stems];
const together = () => $("together").checked;
// The tracks that act as one when the given track is played, paused or moved.
const group = track => track.stem && together() ? stems : [track];

async function play(track) {
  if (!context && window.AudioContext) {
    try { navigator.audioSession.type = "playback"; } catch {} // play even with the silent switch on
    context = new AudioContext();
  }
  const members = group(track);
  tracks.filter(t => !members.includes(t)).forEach(t => t.audio.pause());
  members.forEach(t => t.connect());
  context?.resume();
  if (members.length > 1) {
    const at = track.audio.ended ? 0 : track.audio.currentTime;
    members.forEach(t => { t.audio.currentTime = at; });
  }
  try { await Promise.all(members.map(t => t.audio.play())); }
  catch { members.forEach(t => t.audio.pause()); say("Tap Play again to start the audio."); }
}
function pause(track) { group(track).forEach(t => t.audio.pause()); }
function jump(track, part) {
  const at = Math.min(Math.max(part, 0), 1) * (track.audio.duration || 0);
  group(track).forEach(t => { t.audio.currentTime = at; t.update(); });
}

// Keep the two stems lined up while they play together.
setInterval(() => {
  const [a, b] = stems.map(t => t.audio);
  if (together() && !a.paused && !b.paused && Math.abs(a.currentTime - b.currentTime) > 0.05)
    b.currentTime = a.currentTime;
}, 500);
stems.forEach(t => {
  // If one stem is interrupted (a call, the lock screen), stop its partner too.
  t.audio.addEventListener("pause", () => {
    if (together() && !t.audio.ended) stems.forEach(o => o !== t && o.audio.pause());
  });
});

$("together").onchange = () => tracks.forEach(t => t.audio.pause());
$("stop").onclick = () => tracks.forEach(t => { t.audio.pause(); t.audio.currentTime = 0; t.update(); });
addEventListener("resize", () => stems.forEach(t => t.update()));

/* ---------- choosing a file ---------- */

function choose(next) {
  if (!next || worker) return;
  const problem = !/\.mp3$/i.test(next.name) ? "Only MP3 files are supported."
    : next.size > MAX_BYTES ? "That file is larger than 50 MB."
    : !next.size ? "That file is empty." : null;
  if (problem) return say(problem);

  const probe = new Audio(), url = URL.createObjectURL(next);
  const done = error => {
    URL.revokeObjectURL(url);
    if (error) return say(error);
    file = next;
    say("");
    $("filename").textContent = next.name;
    $("details").textContent = `${(next.size / 1048576).toFixed(1)} MB · ${clock(probe.duration)}`;
    $("drop").hidden = true;
    $("chosen").hidden = $("actions").hidden = false;
    $("results").hidden = $("progress").hidden = true;
    stems.forEach(t => t.clear());
    original.load(next);
    $("listen").hidden = false;
  };
  probe.onloadedmetadata = () => done(probe.duration > 601 ? "That song is longer than 10 minutes." : null);
  probe.onerror = () => done("This file is damaged or is not a real MP3.");
  probe.src = url;
}

for (const id of ["browse", "replace"]) $(id).onclick = () => $("file").click();
$("file").onchange = () => { choose($("file").files[0]); $("file").value = ""; };
addEventListener("dragover", e => { e.preventDefault(); $("drop").classList.add("over"); });
addEventListener("dragleave", e => { if (!e.relatedTarget) $("drop").classList.remove("over"); });
addEventListener("drop", e => {
  e.preventDefault();
  $("drop").classList.remove("over");
  choose(e.dataTransfer.files[0]);
});

/* ---------- separating ---------- */

const STEPS = ["Loading", "Processing audio", "Separating", "Preparing files", "Completed"];
$("steps").innerHTML = STEPS.map(s => `<li>${s}</li>`).join("");
function step(n) {
  [...$("steps").children].forEach((li, i) => {
    li.className = i < n || n === 4 ? "done" : i === n ? "now" : "";
  });
}
function bar(value) {
  value === null ? $("bar").removeAttribute("value") : $("bar").value = value;
}
const stepFor = status => /^Separating/.test(status) ? 2 : /^Preparing/.test(status) ? 3
  : /^Starting/.test(status) ? 1 : 0;

function busy(on) {
  $("split").disabled = $("replace").disabled = $("better").disabled = on;
  $("cancel").hidden = !on;
}

function finish(message) {
  worker?.terminate(); // also frees the model's memory
  worker = null;
  lock?.release().catch(() => {});
  lock = null;
  try { localStorage.removeItem(FLAG); } catch {}
  busy(false);
  say(message);
}
const fail = message => { $("progress").hidden = true; finish(message); };

async function decode(source) {
  const offline = new OfflineAudioContext(2, 1, 44100); // also resamples to 44.1 kHz
  const audio = await offline.decodeAudioData(await source.arrayBuffer());
  return {
    left: audio.getChannelData(0).slice(),
    right: audio.getChannelData(audio.numberOfChannels > 1 ? 1 : 0).slice(),
  };
}

function showResults(data) {
  const stem = file.name.replace(/\.mp3$/i, "");
  const results = [
    [instrumental, data.instrumental, `${stem}_instrumental.mp3`],
    [vocals, data.vocals, `${stem}_vocals.mp3`],
  ];
  $("results").hidden = false; // show first so the waveforms have a size
  results.forEach(([track, result, name]) => {
    track.load(result.blob, result.peaks, name);
    track.update();
  });
  $("both").onclick = async () => {
    $("both").disabled = true;
    const zip = await makeZip(results.map(([, result, name]) => ({name, blob: result.blob})));
    if (zipUrl) URL.revokeObjectURL(zipUrl);
    zipUrl = URL.createObjectURL(zip);
    Object.assign(document.createElement("a"), {href: zipUrl, download: `${stem}_stems.zip`}).click();
    $("both").disabled = false;
  };
}

$("split").onclick = async () => {
  if (!file || worker) return;
  tracks.forEach(t => t.audio.pause());
  stems.forEach(t => t.clear());
  busy(true);
  say("");
  $("results").hidden = true;
  $("progress").hidden = false;
  $("status").textContent = "Loading…";
  step(0);
  bar(null);

  const job = worker = new Worker("worker.js?v=1.1", {type: "module"});
  let audio;
  try { audio = await decode(file); }
  catch { return job === worker && fail("This file is damaged or is not a real MP3."); }
  if (job !== worker) return; // cancelled while decoding

  try { localStorage.setItem(FLAG, "Loading"); } catch {}
  navigator.wakeLock?.request("screen").then(l => job === worker ? lock = l : l.release()).catch(() => {});

  job.onerror = () => fail("The AI could not start. Check your connection, or update your browser.");
  job.onmessage = ({data}) => {
    if (data.type === "error") return fail(data.message);
    if (data.type === "done") {
      showResults(data);
      step(4);
      bar(1);
      $("status").textContent = "Completed";
      return finish("");
    }
    let text = data.status;
    step(stepFor(text));
    bar(data.value);
    if (data.value !== null) text += ` · ${Math.floor(data.value * 100)}%`;
    try { localStorage.setItem(FLAG, text); } catch {}
    if (data.remaining) text += ` · about ${Math.ceil(data.remaining / 60)} min left`;
    $("status").textContent = text;
  };
  job.postMessage({...audio, phone: PHONE, better: $("better").checked}, [audio.left.buffer, audio.right.buffer]);
};

$("cancel").onclick = () => fail("Cancelled.");
addEventListener("pagehide", () => { try { localStorage.removeItem(FLAG); } catch {} });

/* ---------- start-up checks ---------- */

$("quality").hidden = !PHONE; // computers always use the dedicated instrumental model
try { $("better").checked = localStorage.getItem("lq-vs-better") !== "no"; } catch {}
$("better").onchange = () => {
  try { localStorage.setItem("lq-vs-better", $("better").checked ? "yes" : "no"); } catch {}
};

try {
  const stopped = localStorage.getItem(FLAG);
  if (stopped) {
    say(`The last split stopped at: "${stopped}". If the page reloaded by itself, this device ran out of memory. Close other apps and tabs, turn off the better instrumental, or use a computer.`);
    localStorage.removeItem(FLAG);
  }
} catch {}
if (!window.WebAssembly || !window.Worker || !window.OfflineAudioContext) {
  say("This browser cannot run the AI model. Please update it.");
  $("browse").disabled = true;
}
