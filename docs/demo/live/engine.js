/* The spiking layer and gesture read-out, in plain JavaScript.
   Mirrors bench/sparse_snn.py (clocked LIF, 10 ms steps, lateral inhibition) and bench/gesture.py. */
(function (root) {
  const H = 256, C = 11, N_PIX = 32768, STEPS = 50;

  class Engine {
    constructor(weights /* Int8Array N_PIX*H */, readout /* Float32Array */) {
      this.W = weights;
      let o = 0;
      const take = n => readout.subarray(o, o += n);
      this.mu = take(2 * H); this.sd = take(2 * H); this.coef = take(C * 2 * H); this.b = take(C);
      this.cur = new Float32Array(H);
    }

    /* steps: array of STEPS Uint16Arrays/arrays of pixel indices (one entry per event).
       Returns log spike counts for the two halves of the window (512 numbers) and the spike total. */
    window(steps) {
      const W = this.W, cur = this.cur, v = new Float32Array(H), s = new Uint8Array(H);
      const counts = new Float32Array(2 * H);
      let prev = 0, total = 0;
      for (let k = 0; k < STEPS; k++) {
        cur.fill(0);
        const ev = steps[k];
        for (let e = 0; e < ev.length; e++) {
          const row = ev[e] * H;
          for (let h = 0; h < H; h++) cur[h] += W[row + h];
        }
        let fired = 0;
        const half = k < STEPS / 2 ? 0 : H;
        for (let h = 0; h < H; h++) {
          let x = v[h];
          if (k > 0) x -= 0.1 * (prev - s[h]);
          x += (cur[h] / 127 - x) / 2;
          if (x >= 1) { v[h] = 0; s[h] = 1; fired++; counts[half + h]++; }
          else { v[h] = x; s[h] = 0; }
        }
        prev = fired; total += fired;
      }
      for (let i = 0; i < counts.length; i++) counts[i] = Math.log1p(counts[i]);
      return { features: counts, spikes: total };
    }

    probs(f) {
      const out = new Array(C);
      let max = -Infinity, sum = 0;
      for (let c = 0; c < C; c++) {
        let z = this.b[c];
        for (let i = 0; i < 2 * H; i++) z += this.coef[c * 2 * H + i] * (f[i] - this.mu[i]) / this.sd[i];
        out[c] = z; if (z > max) max = z;
      }
      for (let c = 0; c < C; c++) sum += out[c] = Math.exp(out[c] - max);
      return out.map(x => x / sum);
    }
  }

  const api = { Engine, H, C, N_PIX, STEPS };
  if (typeof module !== 'undefined') module.exports = api; else root.SNN = api;
})(typeof window !== 'undefined' ? window : globalThis);
