/**
 * Bring-your-own-key storage for the user's Gemini API key.
 *
 * By default the key is kept only for this browser tab (sessionStorage).
 * With "remember on this device" it goes in localStorage instead.
 * It is sent to Speechably's backend in the X-Gemini-Key header on each
 * request that needs Gemini, and the backend never stores it.
 */
import { useEffect, useState } from 'react';

const KEY = 'speechably.geminiKey';
const listeners = new Set();

const safe = (fn, fallback = null) => {
  try { return fn(); } catch (e) { return fallback; }
};

export const getGeminiKey = () =>
  safe(() => sessionStorage.getItem(KEY)) || safe(() => localStorage.getItem(KEY)) || '';

export const hasGeminiKey = () => getGeminiKey().length > 0;

export const setGeminiKey = (value, remember = false) => {
  const v = (value || '').trim();
  safe(() => sessionStorage.removeItem(KEY));
  safe(() => localStorage.removeItem(KEY));
  if (v) {
    safe(() => (remember ? localStorage : sessionStorage).setItem(KEY, v));
  }
  listeners.forEach((fn) => fn(v));
};

export const isRemembered = () => !!safe(() => localStorage.getItem(KEY));

export const onGeminiKeyChange = (fn) => {
  listeners.add(fn);
  return () => listeners.delete(fn);
};

/** React hook: true while the user has a Gemini key in this browser. */
export const useHasGeminiKey = () => {
  const [has, setHas] = useState(hasGeminiKey());
  useEffect(() => onGeminiKeyChange((k) => setHas(!!k)), []);
  return has;
};

/** Ask any mounted ApiKeySettings dialog to open. */
export const requestGeminiKey = () => {
  window.dispatchEvent(new CustomEvent('speechably:need-key'));
};
