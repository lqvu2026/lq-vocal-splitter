// Runs the whole separation off the main thread. Terminating the worker cancels.
import {CHUNK, TRIM, STEP, DIM_F, DIM_T, configure, stft, istft} from "./dsp.js";

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const LAME = "https://cdn.jsdelivr.net/npm/@breezystack/lamejs@1.2.7/dist/lamejs.iife.js";
// Both models are by the Ultimate Vocal Remover team.
const repo = (name, mirror) => `https://huggingface.co/${mirror}/resolve/main/${name}`;
const MODELS = {
  computer: { // UVR-MDX-NET Inst HQ 3: best quality, needs well over 1 GB of memory
    urls: ["seanghay/uvr_models", "Blane187/all_public_uvr_models"]
      .map(m => repo("UVR-MDX-NET-Inst_HQ_3.onnx", m)),
    bytes: 66759214,
    sha: "317554b07fe1ea5279a77f2b1520a41ea4b93432560c4ffd08792c30fddf9adc",
    dimF: 3072, dimT: 256, compensate: 1.022, gives: "instrumental",
    makes: ["instrumental", "vocals"],
  },
  phoneVocals: { // UVR-MDX-NET 3 with short chunks: about a quarter of the memory
    urls: ["seanghay/uvr_models", "Blane187/all_public_uvr_models"]
      .map(m => repo("UVR_MDXNET_3_9662.onnx", m)),
    bytes: 29704436,
    sha: "e02220e80d8253f4c2209f8924298b2b686bbdf2868b788ff5500fb9bd94aadc",
    dimF: 2048, dimT: 128, compensate: 1.035, gives: "vocals", makes: ["vocals", "instrumental"],
    // The file declares 256 time frames for its input and output; make both 128.
    patchAt: [29704381, 29704427], patch: [0x80, 0x01], // 128
  },
};
// The dedicated instrumental model with very short chunks, so it fits in a phone's memory.
MODELS.phoneInstrumental = {...MODELS.computer, dimT: 64, makes: ["instrumental"],
  patchAt: [66759159, 66759205], patch: [0xc0, 0x00]}; // 64
const say = (status, value = null) => postMessage({type: "status", status, value});

async function loadModel(spec) {
  let cache = null;
  try { cache = await caches.open("lq-vocal-splitter-model-1"); } catch {}
  const saved = await cache?.match(spec.urls[0]);
  if (saved) { say("Loading the AI model…"); return saved.arrayBuffer(); }

  for (const url of spec.urls) {
    try {
      const res = await fetch(url);
      if (!res.ok) continue;
      const data = new Uint8Array(spec.bytes);
      const reader = res.body.getReader();
      let got = 0;
      for (;;) {
        const {done, value} = await reader.read();
        if (done) break;
        data.set(value, got);
        got += value.length;
        say(`Downloading the AI model (${Math.round(spec.bytes / 1e6)} MB, first time only)`, got / spec.bytes);
      }
      const hash = [...new Uint8Array(await crypto.subtle.digest("SHA-256", data))]
        .map(b => b.toString(16).padStart(2, "0")).join("");
      if (got !== spec.bytes || hash !== spec.sha) continue;
      try { await cache?.put(spec.urls[0], new Response(data)); } catch {}
      return data.buffer;
    } catch (e) { console.warn(e); }
  }
  throw new Error("The AI model could not be downloaded. Check your connection and try again.");
}

async function createSession(model, useGpu) {
  if (useGpu && navigator.gpu && await navigator.gpu.requestAdapter().catch(() => null)) {
    try {
      const ort = await import(ORT + "ort.webgpu.min.mjs");
      ort.env.wasm.wasmPaths = ORT;
      ort.env.wasm.numThreads = 1;
      const session = await ort.InferenceSession.create(model, {executionProviders: ["webgpu"]});
      return {ort, session, backend: "gpu"};
    } catch (e) { console.warn("WebGPU failed, using the processor instead", e); }
  }
  const ort = await import(ORT + "ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1; // GitHub Pages cannot enable multithreading
  const session = await ort.InferenceSession.create(model,
    {executionProviders: ["wasm"], enableCpuMemArena: false});
  return {ort, session, backend: "processor"};
}

async function encodeMp3(lame, label, length, sample) {
  // Turn a track down only if it would clip.
  let peak = 1;
  for (let c = 0; c < 2; c++)
    for (let i = 0; i < length; i++) peak = Math.max(peak, Math.abs(sample(c, i)));
  // Loudest value in each of 600 slices, for drawing the waveform.
  const peaks = new Float32Array(600);
  for (let b = 0; b < 600; b++) {
    const end = Math.floor((b + 1) * length / 600);
    for (let i = Math.floor(b * length / 600); i < end; i++)
      peaks[b] = Math.max(peaks[b], Math.abs(sample(0, i)) / peak, Math.abs(sample(1, i)) / peak);
  }
  const encoder = new lame.Mp3Encoder(2, 44100, 256);
  const parts = [], size = 1152 * 100;
  const pcm = [new Int16Array(size), new Int16Array(size)];
  for (let at = 0; at < length; at += size) {
    const n = Math.min(size, length - at);
    for (let c = 0; c < 2; c++)
      for (let i = 0; i < n; i++) pcm[c][i] = sample(c, at + i) / peak * 32767;
    parts.push(new Uint8Array(encoder.encodeBuffer(pcm[0].subarray(0, n), pcm[1].subarray(0, n))));
    say(label, at / length);
  }
  parts.push(new Uint8Array(encoder.flush()));
  return {blob: new Blob(parts, {type: "audio/mpeg"}), peaks};
}

// Runs one model over the whole song and returns its estimate as [left, right].
// `limit` is an earlier instrumental estimate. Where it is quieter than this model's
// answer, at any moment and pitch, it wins. That removes more of the leftover voice.
async function separate(spec, mix, phone, stepName, limit) {
  configure(spec.dimF, spec.dimT);
  let model = await loadModel(spec);
  if (spec.patchAt) {
    const bytes = new Uint8Array(model);
    for (const at of spec.patchAt) bytes.set(spec.patch, at + 3);
  }
  say("Starting the AI model…");
  // Phones stay on the plain processor build: the GPU path uses far more memory in Safari.
  const {ort, session, backend} = await createSession(model, !phone);
  model = null;
  const length = mix[0].length;
  const found = [new Float32Array(length), new Float32Array(length)];
  const input = new Float32Array(4 * DIM_F * DIM_T);
  const piece = new Float32Array(CHUNK);
  const other = limit && new Float32Array(input.length);
  const chunks = Math.ceil(length / STEP);
  const label = `Separating ${stepName} (${phone ? "phone mode" : backend})`;
  const started = performance.now();

  for (let k = 0; k < chunks; k++) {
    postMessage({type: "status", status: label, value: k / chunks,
      remaining: k ? (performance.now() - started) / k * (chunks - k) / 1000 : null});
    const from = k * STEP - TRIM;
    for (let c = 0; c < 2; c++) {
      piece.fill(0);
      const a = Math.max(0, from), b = Math.min(length, from + CHUNK);
      piece.set(mix[c].subarray(a, b), a - from);
      stft(piece, c, input);
      if (limit) {
        piece.fill(0);
        for (let i = a; i < b; i++) piece[i - from] = limit[c][i] / 16384;
        stft(piece, c, other);
      }
    }
    const tensor = new ort.Tensor("float32", input, [1, 4, DIM_F, DIM_T]);
    const result = await session.run({[session.inputNames[0]]: tensor});
    const output = result[session.outputNames[0]];
    const data = output.getData ? await output.getData() : output.data;
    if (limit) {
      const bins = DIM_F * DIM_T, scale = spec.compensate;
      for (const re of [0, 2 * bins]) { // left, then right; imaginary parts follow real
        for (let j = re; j < re + bins; j++) {
          const x = other[j], y = other[j + bins];
          if (x * x + y * y < (data[j] ** 2 + data[j + bins] ** 2) * scale * scale) {
            data[j] = x / scale;
            data[j + bins] = y / scale;
          }
        }
      }
    }
    for (let c = 0; c < 2; c++) {
      istft(data, c, piece);
      const n = Math.min(STEP, length - k * STEP);
      for (let i = 0; i < n; i++) found[c][k * STEP + i] = piece[TRIM + i] * spec.compensate;
    }
    output.dispose?.();
  }
  await session.release();
  return found;
}

onmessage = async ({data: {left, right, phone, better}}) => {
  try {
    say("Loading…");
    const mix = [left, right], length = left.length;
    const lame = new Function(await (await fetch(LAME)).text() + "; return lamejs;")();
    const passes = !phone ? [MODELS.computer]
      : better ? [{...MODELS.phoneVocals, makes: ["vocals"]}, MODELS.phoneInstrumental]
      : [MODELS.phoneVocals];
    const tracks = {};
    let limit = null;
    for (const [i, spec] of passes.entries()) {
      const stepName = passes.length > 1 ? (i ? "the instrumental, step 2 of 2" : "the vocals, step 1 of 2")
        : "vocals and instruments";
      const found = await separate(spec, mix, phone, stepName, limit);
      // Remember "mix minus vocals" for the second pass, as 16-bit to save memory.
      if (passes.length > 1 && i === 0) {
        limit = found.map((voice, c) => Int16Array.from(voice,
          (v, j) => Math.max(-32768, Math.min(32767, (mix[c][j] - v) * 16384))));
      }
      // Encode right away, so this pass's audio can be freed before the next model loads.
      for (const name of spec.makes) {
        const sample = name === spec.gives
          ? (c, j) => found[c][j] : (c, j) => mix[c][j] - found[c][j];
        tracks[name] = await encodeMp3(lame, `Preparing the ${name}`, length, sample);
      }
    }
    postMessage({type: "done", ...tracks});
  } catch (e) {
    console.error(e);
    const memory = /memory|alloc|OOM/i.test(String(e?.message || e));
    postMessage({type: "error", message: memory
      ? "This device does not have enough memory for this song. Try turning off the better instrumental, or use a computer."
      : "Separation failed: " + (e?.message || e)});
  }
};
