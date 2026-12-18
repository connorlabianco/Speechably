import { useEffect, useState } from 'react';
import { apiFetch } from './api';

/**
 * What the backend can do without a Gemini key (GET /api/capabilities).
 * Fetched once and cached. If the request fails (older backend), assume a key is required.
 */
const FALLBACK = { keyless: false, text_model: null, whisper_model: null, gemini_models: [] };
let cached = null;
let pending = null;

export const getCapabilities = () => {
  if (cached) return Promise.resolve(cached);
  if (!pending) {
    pending = apiFetch('/capabilities')
      .then((c) => { cached = { ...FALLBACK, ...c }; return cached; })
      .catch(() => FALLBACK)
      .finally(() => { pending = null; });
  }
  return pending;
};

/** null while loading, then the capabilities object. */
export const useCapabilities = () => {
  const [caps, setCaps] = useState(cached);
  useEffect(() => {
    let live = true;
    getCapabilities().then((c) => live && setCaps(c));
    return () => { live = false; };
  }, []);
  return caps;
};

export const KEYLESS_NOTE =
  'No key needed: transcription, voice and words analysis run on open models. ' +
  'Add your own Gemini key for richer coaching and the coach chat.';
