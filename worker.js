importScripts('./cactus.js', './itn_id.js');

const CACHE_NAME = 'arbo-asr-id-v1';
const SAMPLE_RATE = 16000;
const RMS_FLOOR = 0.0018;
const RMS_TARGET = 0.125;
const MAX_GAIN = 6.0;
const PEAK_CLAMP = 0.95;
const VAD_FRAME_MS = 20;
const VAD_PAD_MS = 250;
const VAD_MIN_SPEECH_RMS = 0.0035;
const VAD_NOISE_PERCENTILE = 0.15;
const VAD_NOISE_MULT = 2.5;
const VAD_PEAK_RATIO = 0.08;
const VAD_MIN_CONSECUTIVE_FRAMES = 2;

const state = {
  modulePromise: null,
  module: null,
  modelLoaded: false,
  modelName: null,
  modelBytes: 0,
};

async function getModule() {
  if (state.module) {
    return state.module;
  }
  if (!state.modulePromise) {
    state.modulePromise = createCactus().then((M) => {
      state.module = M;
      return M;
    });
  }
  return state.modulePromise;
}

function allocUtf8(M, str) {
  if (!str) {
    return 0;
  }
  const bytes = new TextEncoder().encode(`${str}\0`);
  const ptr = M._malloc(bytes.length);
  if (!ptr) {
    throw new Error('WASM _malloc failed for string buffer');
  }
  M.HEAPU8.set(bytes, ptr);
  return ptr;
}

function readLastError(M) {
  if (typeof M._cactus_last_error === 'function') {
    const errPtr = M._cactus_last_error();
    if (errPtr) {
      return M.UTF8ToString(errPtr);
    }
  }
  return 'Unknown Cactus WASM error';
}

function normalizeKeywords(keywords) {
  if (!keywords) {
    return '';
  }
  const lines = Array.isArray(keywords) ? keywords : String(keywords).split(/\r?\n/);
  return lines
    .map((line) => String(line).trim())
    .filter(Boolean)
    .join('\n');
}

function trimSilencePcm(pcm, sampleRate = SAMPLE_RATE, padMs = VAD_PAD_MS) {
  if (!pcm || pcm.length === 0) {
    return { pcm: new Float32Array(0), hasSpeech: false };
  }

  const frameLen = Math.max(1, Math.floor(sampleRate * (VAD_FRAME_MS / 1000)));
  const frameRms = [];
  let peakRms = 0;

  for (let start = 0; start < pcm.length; start += frameLen) {
    const end = Math.min(start + frameLen, pcm.length);
    let sumSq = 0;
    for (let i = start; i < end; i += 1) {
      const s = pcm[i];
      sumSq += s * s;
    }
    const rms = Math.sqrt(sumSq / (end - start));
    frameRms.push(rms);
    if (rms > peakRms) {
      peakRms = rms;
    }
  }

  if (peakRms < VAD_MIN_SPEECH_RMS) {
    return { pcm: new Float32Array(0), hasSpeech: false };
  }

  const ordered = frameRms.slice().sort((a, b) => a - b);
  let noiseFloor = ordered[0];
  if (ordered.length > 1) {
    const pos = (ordered.length - 1) * VAD_NOISE_PERCENTILE;
    const lo = Math.floor(pos);
    const hi = Math.min(lo + 1, ordered.length - 1);
    const frac = pos - lo;
    noiseFloor = ordered[lo] * (1 - frac) + ordered[hi] * frac;
  }

  const thresh = Math.max(
    VAD_MIN_SPEECH_RMS,
    noiseFloor * VAD_NOISE_MULT,
    peakRms * VAD_PEAK_RATIO,
  );

  let firstSpeech = -1;
  let lastSpeech = -1;
  let runStart = -1;

  for (let i = 0; i < frameRms.length; i += 1) {
    if (frameRms[i] >= thresh) {
      if (runStart === -1) {
        runStart = i;
      }
    } else if (runStart !== -1) {
      if (i - runStart >= VAD_MIN_CONSECUTIVE_FRAMES) {
        if (firstSpeech === -1) {
          firstSpeech = runStart;
        }
        lastSpeech = i - 1;
      }
      runStart = -1;
    }
  }

  if (runStart !== -1 && frameRms.length - runStart >= VAD_MIN_CONSECUTIVE_FRAMES) {
    if (firstSpeech === -1) {
      firstSpeech = runStart;
    }
    lastSpeech = frameRms.length - 1;
  }

  if (firstSpeech === -1 || lastSpeech === -1) {
    return { pcm: new Float32Array(0), hasSpeech: false };
  }

  const padSamples = Math.max(0, Math.floor((sampleRate * padMs) / 1000));
  const trimStart = Math.max(0, firstSpeech * frameLen - padSamples);
  const trimEnd = Math.min(pcm.length, (lastSpeech + 1) * frameLen + padSamples);
  return { pcm: pcm.subarray(trimStart, trimEnd), hasSpeech: true };
}

function normalizePcmRms(pcm) {
  if (!pcm || pcm.length === 0) {
    return pcm;
  }
  let sumSq = 0;
  for (let i = 0; i < pcm.length; i += 1) {
    const s = pcm[i];
    sumSq += s * s;
  }
  const rms = Math.sqrt(sumSq / pcm.length);
  if (rms < RMS_FLOOR || rms >= RMS_TARGET) {
    return pcm;
  }
  const gain = Math.min(RMS_TARGET / rms, MAX_GAIN);
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i += 1) {
    out[i] = Math.max(-PEAK_CLAMP, Math.min(PEAK_CLAMP, pcm[i] * gain));
  }
  return out;
}

async function openModelCache() {
  if (typeof caches === 'undefined') {
    return null;
  }
  try {
    return await caches.open(CACHE_NAME);
  } catch {
    return null;
  }
}

async function loadModelBytes(bytes, name) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength === 0) {
    throw new Error('Model buffer is empty');
  }

  const M = await getModule();
  const ptr = M._malloc(bytes.byteLength);
  if (!ptr) {
    throw new Error(`WASM _malloc failed for ${bytes.byteLength} bytes`);
  }

  try {
    M.HEAPU8.set(bytes, ptr);
    const rc = M._cactus_load(ptr, BigInt(bytes.byteLength));
    if (rc !== 0) {
      throw new Error(`cactus_load failed (rc=${rc}): ${readLastError(M)}`);
    }
  } finally {
    M._free(ptr);
  }

  state.modelLoaded = true;
  state.modelName = name || 'model.cact';
  state.modelBytes = bytes.byteLength;
}

async function fetchModelWithProgress(url) {
  const cache = await openModelCache();
  if (cache) {
    try {
      const cachedResp = await cache.match(url);
      if (cachedResp && cachedResp.ok) {
        const buf = await cachedResp.arrayBuffer();
        const bytes = new Uint8Array(buf);
        self.postMessage({
          type: 'progress',
          loaded: bytes.byteLength,
          total: bytes.byteLength,
          stage: 'cached',
        });
        return { bytes, cached: true };
      }
    } catch {
      // Cache lookup failed; fall through to network fetch.
    }
  }

  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch model (${resp.status} ${resp.statusText}): ${url}`);
  }

  const contentLength = Number(resp.headers.get('content-length') || 0);
  const total = Number.isFinite(contentLength) && contentLength > 0 ? contentLength : 0;

  let bytes;
  if (resp.body && typeof resp.body.getReader === 'function') {
    const reader = resp.body.getReader();
    const chunks = [];
    let loaded = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }
      chunks.push(value);
      loaded += value.byteLength;
      self.postMessage({
        type: 'progress',
        loaded,
        total,
        stage: 'downloading',
      });
    }

    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (let i = 0; i < chunks.length; i += 1) {
      bytes.set(chunks[i], offset);
      offset += chunks[i].byteLength;
    }
  } else {
    const buf = await resp.arrayBuffer();
    bytes = new Uint8Array(buf);
    self.postMessage({
      type: 'progress',
      loaded: bytes.byteLength,
      total: bytes.byteLength,
      stage: 'downloading',
    });
  }

  if (cache) {
    try {
      const cacheResp = new Response(bytes, {
        headers: {
          'Content-Type': 'application/octet-stream',
          'Content-Length': String(bytes.byteLength),
        },
      });
      await cache.put(url, cacheResp);
    } catch {
      // Cache write failure is non-fatal (e.g. quota exceeded or opaque origin).
    }
  }

  return { bytes, cached: false };
}

function modelNameFromUrl(url) {
  try {
    const u = new URL(url, self.location ? self.location.href : undefined);
    const parts = u.pathname.split('/').filter(Boolean);
    return parts[parts.length - 1] || url;
  } catch {
    const parts = String(url).split('/').filter(Boolean);
    return parts[parts.length - 1] || 'model.cact';
  }
}

async function handleLoadUrl(msg) {
  const url = String(msg.url || '').trim();
  if (!url) {
    throw new Error('Model URL is empty');
  }
  const { bytes, cached } = await fetchModelWithProgress(url);
  const name = modelNameFromUrl(url);
  self.postMessage({
    type: 'progress',
    loaded: bytes.byteLength,
    total: bytes.byteLength,
    stage: 'initializing',
  });
  await loadModelBytes(bytes, name);
  self.postMessage({
    type: 'loaded',
    name: state.modelName,
    bytes: state.modelBytes,
    cached,
  });
}

async function handleLoadBytes(msg) {
  const buffer = msg.buffer;
  if (!buffer) {
    throw new Error('No model ArrayBuffer provided');
  }
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const name = msg.name || 'local-model.cact';
  self.postMessage({
    type: 'progress',
    loaded: bytes.byteLength,
    total: bytes.byteLength,
    stage: 'initializing',
  });
  await loadModelBytes(bytes, name);
  self.postMessage({
    type: 'loaded',
    name: state.modelName,
    bytes: state.modelBytes,
    cached: false,
  });
}

async function handleTranscribe(msg) {
  if (!state.modelLoaded || !state.module) {
    throw new Error('Model is not loaded yet');
  }

  const pcm = msg.pcm instanceof Float32Array ? msg.pcm : new Float32Array(msg.pcm || 0);
  if (pcm.length === 0) {
    throw new Error('Audio buffer is empty');
  }

  const M = state.module;
  const language = msg.language ? String(msg.language).trim() : '';
  const keywords = normalizeKeywords(msg.keywords);
  const applyItn = Boolean(msg.itn);

  const t0 = performance.now();
  const { pcm: trimmed, hasSpeech } = trimSilencePcm(pcm, SAMPLE_RATE, VAD_PAD_MS);
  if (!hasSpeech || trimmed.length === 0) {
    self.postMessage({
      type: 'result',
      raw_text: '',
      text: '',
      language: language || 'id',
      ttft_ms: 0,
      decode_tps: 0,
      elapsed_ms: performance.now() - t0,
      audio_sec: pcm.length / SAMPLE_RATE,
    });
    return;
  }

  const normalized = normalizePcmRms(trimmed);
  const outCap = Math.max(65536, Math.ceil(normalized.length / SAMPLE_RATE) * 16384);
  let pcmPtr = 0;
  let langPtr = 0;
  let kwPtr = 0;
  let outPtr = 0;

  let jsonStr = '';

  try {
    pcmPtr = M._malloc(normalized.length * 4);
    if (!pcmPtr) {
      throw new Error('WASM _malloc failed for PCM buffer');
    }
    new Float32Array(M.HEAPU8.buffer, pcmPtr, normalized.length).set(normalized);

    langPtr = allocUtf8(M, language);
    kwPtr = allocUtf8(M, keywords);

    outPtr = M._malloc(outCap);
    if (!outPtr) {
      throw new Error('WASM _malloc failed for output buffer');
    }

    const rc = M._cactus_transcribe(pcmPtr, normalized.length, langPtr, kwPtr, 0, outPtr, outCap);
    if (rc < 0) {
      throw new Error(`cactus_transcribe failed (rc=${rc}): ${readLastError(M)}`);
    }

    jsonStr = M.UTF8ToString(outPtr);
  } finally {
    if (outPtr) M._free(outPtr);
    if (kwPtr) M._free(kwPtr);
    if (langPtr) M._free(langPtr);
    if (pcmPtr) M._free(pcmPtr);
  }

  const elapsedMs = performance.now() - t0;
  const parsed = JSON.parse(jsonStr);
  const rawText = typeof parsed.text === 'string' ? parsed.text.trim() : '';
  const finalText = applyItn ? self.normalizeIdItn(rawText) : rawText;

  self.postMessage({
    type: 'result',
    raw_text: rawText,
    text: finalText,
    language: parsed.language || language || 'id',
    ttft_ms: typeof parsed.ttft_ms === 'number' ? parsed.ttft_ms : 0,
    decode_tps: typeof parsed.decode_tps === 'number' ? parsed.decode_tps : 0,
    elapsed_ms: elapsedMs,
    audio_sec: pcm.length / SAMPLE_RATE,
  });
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  const op = msg.type || 'unknown';
  try {
    if (op === 'load_url') {
      await handleLoadUrl(msg);
    } else if (op === 'load_bytes') {
      await handleLoadBytes(msg);
    } else if (op === 'transcribe') {
      await handleTranscribe(msg);
    } else if (op === 'clear_cache') {
      if (typeof caches !== 'undefined') {
        await caches.delete(CACHE_NAME);
      }
      self.postMessage({ type: 'cache_cleared' });
    } else {
      throw new Error(`Unknown worker message type: ${op}`);
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      op,
      message: err && err.message ? err.message : String(err),
    });
  }
};
