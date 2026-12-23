// Runs the whole separation off the main thread. Terminating the worker cancels.
import {CHUNK, TRIM, STEP, DIM_F, DIM_T, stft, istft} from "./dsp.js";

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const LAME = "https://cdn.jsdelivr.net/npm/@breezystack/lamejs@1.2.7/dist/lamejs.iife.js";
// UVR-MDX-NET Inst HQ 3, by the Ultimate Vocal Remover team.
const MODELS = [
  "https://huggingface.co/seanghay/uvr_models/resolve/main/UVR-MDX-NET-Inst_HQ_3.onnx",
  "https://huggingface.co/Blane187/all_public_uvr_models/resolve/main/UVR-MDX-NET-Inst_HQ_3.onnx",
];
const MODEL_BYTES = 66759214;
const MODEL_SHA = "317554b07fe1ea5279a77f2b1520a41ea4b93432560c4ffd08792c30fddf9adc";
const COMPENSATE = 1.022;

const say = (status, value = null) => postMessage({type: "status", status, value});

async function loadModel() {
  let cache = null;
  try { cache = await caches.open("lq-vocal-splitter-model-1"); } catch {}
  const saved = await cache?.match(MODELS[0]);
  if (saved) { say("Loading the AI model…"); return saved.arrayBuffer(); }

  for (const url of MODELS) {
    try {
      const res = await fetch(url);
      if (!res.ok) continue;
      const data = new Uint8Array(MODEL_BYTES);
      const reader = res.body.getReader();
      let got = 0;
      for (;;) {
        const {done, value} = await reader.read();
        if (done) break;
        data.set(value, got);
        got += value.length;
        say("Downloading the AI model (67 MB, first time only)", got / MODEL_BYTES);
      }
      const hash = [...new Uint8Array(await crypto.subtle.digest("SHA-256", data))]
        .map(b => b.toString(16).padStart(2, "0")).join("");
      if (got !== MODEL_BYTES || hash !== MODEL_SHA) continue;
      try { await cache?.put(MODELS[0], new Response(data)); } catch {}
      return data.buffer;
    } catch (e) { console.warn(e); }
  }
  throw new Error("The AI model could not be downloaded. Check your connection and try again.");
}

async function createSession(model) {
  if (navigator.gpu && await navigator.gpu.requestAdapter().catch(() => null)) {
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
  return new Blob(parts, {type: "audio/mpeg"});
}

onmessage = async ({data: {left, right}}) => {
  try {
    say("Loading…");
    const model = await loadModel();
    say("Starting the AI model…");
    const {ort, session, backend} = await createSession(model);
    const mix = [left, right], length = left.length;
    const inst = [new Float32Array(length), new Float32Array(length)];
    const input = new Float32Array(4 * DIM_F * DIM_T);
    const piece = new Float32Array(CHUNK);
    const chunks = Math.ceil(length / STEP);
    const label = `Separating vocals and instruments (${backend})`;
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
      }
      const tensor = new ort.Tensor("float32", input, [1, 4, DIM_F, DIM_T]);
      const result = await session.run({[session.inputNames[0]]: tensor});
      const output = result[session.outputNames[0]];
      const spec = output.getData ? await output.getData() : output.data;
      for (let c = 0; c < 2; c++) {
        istft(spec, c, piece);
        const n = Math.min(STEP, length - k * STEP);
        for (let i = 0; i < n; i++) inst[c][k * STEP + i] = piece[TRIM + i] * COMPENSATE;
      }
      output.dispose?.();
    }
    await session.release();

    const lame = new Function(await (await fetch(LAME)).text() + "; return lamejs;")();
    const instrumental = await encodeMp3(lame, "Preparing the instrumental", length,
      (c, i) => inst[c][i]);
    const vocals = await encodeMp3(lame, "Preparing the vocals", length,
      (c, i) => mix[c][i] - inst[c][i]);
    postMessage({type: "done", instrumental, vocals});
  } catch (e) {
    console.error(e);
    const memory = /memory|alloc|OOM/i.test(String(e?.message || e));
    postMessage({type: "error", message: memory
      ? "This device does not have enough memory for this song. Try a shorter song or a computer."
      : "Separation failed: " + (e?.message || e)});
  }
};
