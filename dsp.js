// Short-time Fourier transform matching what the MDX-Net model was trained with.
export const N_FFT = 6144, HOP = 1024, TRIM = N_FFT / 2;
export let DIM_F, DIM_T, CHUNK, STEP; // set by configure() to suit the model
let padded, acc, norm;

const M = N_FFT / 3; // 2048: radix-2 core of the 3 x 2048 transform
const win = Float32Array.from({length: N_FFT}, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / N_FFT));
const cos = Float64Array.from({length: N_FFT}, (_, i) => Math.cos(2 * Math.PI * i / N_FFT));
const sin = Float64Array.from({length: N_FFT}, (_, i) => Math.sin(2 * Math.PI * i / N_FFT));
const rev = new Uint16Array(M);
for (let i = 1; i < M; i++) rev[i] = (rev[i >> 1] >> 1) | (i & 1 ? M >> 1 : 0);

const subRe = [0, 1, 2].map(() => new Float64Array(M));
const subIm = [0, 1, 2].map(() => new Float64Array(M));

function radix2(re, im) {
  for (let len = 2; len <= M; len <<= 1) {
    const half = len >> 1, stride = N_FFT / len;
    for (let s = 0; s < M; s += len) {
      for (let j = 0; j < half; j++) {
        const wr = cos[j * stride], wi = -sin[j * stride], a = s + j, b = a + half;
        const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
      }
    }
  }
}

// Forward complex FFT of length N_FFT, writing the first `bins` results.
function fft(re, im, outRe, outIm, bins) {
  for (let p = 0; p < 3; p++) {
    const r = subRe[p], x = subIm[p];
    for (let i = 0; i < M; i++) { r[rev[i]] = re[3 * i + p]; x[rev[i]] = im[3 * i + p]; }
    radix2(r, x);
  }
  for (let k = 0; k < bins; k++) {
    const m = k % M;
    let sr = subRe[0][m], si = subIm[0][m];
    for (let p = 1; p < 3; p++) {
      const t = (p * k) % N_FFT, wr = cos[t], wi = -sin[t];
      sr += subRe[p][m] * wr - subIm[p][m] * wi;
      si += subRe[p][m] * wi + subIm[p][m] * wr;
    }
    outRe[k] = sr; outIm[k] = si;
  }
}

const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT);
const fr = new Float64Array(N_FFT), fi = new Float64Array(N_FFT);

export function configure(dimF, dimT) {
  DIM_F = dimF; DIM_T = dimT;
  CHUNK = HOP * (dimT - 1); STEP = CHUNK - 2 * TRIM;
  padded = new Float32Array(CHUNK + N_FFT);
  acc = new Float64Array(CHUNK + N_FFT);
  norm = new Float64Array(CHUNK + N_FFT);
  for (let t = 0; t < dimT; t++)
    for (let i = 0; i < N_FFT; i++) norm[t * HOP + i] += win[i] * win[i];
}

// Writes channel `ch` (0 or 1) of a CHUNK-long signal into a [4, DIM_F, DIM_T] tensor.
export function stft(signal, ch, out) {
  padded.set(signal, TRIM);
  for (let i = 0; i < TRIM; i++) { // reflect padding
    padded[TRIM - 1 - i] = signal[i + 1];
    padded[TRIM + CHUNK + i] = signal[CHUNK - 2 - i];
  }
  const reAt = 2 * ch * DIM_F * DIM_T, imAt = reAt + DIM_F * DIM_T;
  for (let t = 0; t < DIM_T; t++) {
    for (let i = 0; i < N_FFT; i++) { re[i] = padded[t * HOP + i] * win[i]; im[i] = 0; }
    fft(re, im, fr, fi, DIM_F);
    for (let f = 0; f < DIM_F; f++) {
      out[reAt + f * DIM_T + t] = f < 3 ? 0 : fr[f];
      out[imAt + f * DIM_T + t] = f < 3 ? 0 : fi[f];
    }
  }
}

export function istft(spec, ch, out) {
  const reAt = 2 * ch * DIM_F * DIM_T, imAt = reAt + DIM_F * DIM_T;
  acc.fill(0);
  for (let t = 0; t < DIM_T; t++) {
    re.fill(0); im.fill(0);
    for (let f = 0; f < DIM_F; f++) {
      const a = spec[reAt + f * DIM_T + t], b = spec[imAt + f * DIM_T + t];
      re[f] = a; im[f] = -b;                      // conjugate, so fft() inverts
      if (f) { re[N_FFT - f] = a; im[N_FFT - f] = b; }
    }
    fft(re, im, fr, fi, N_FFT);
    for (let i = 0; i < N_FFT; i++) acc[t * HOP + i] += fr[i] / N_FFT * win[i];
  }
  for (let i = 0; i < CHUNK; i++) out[i] = acc[TRIM + i] / norm[TRIM + i];
}
