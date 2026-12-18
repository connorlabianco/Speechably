/**
 * Text-to-speech in the browser (Web Speech API). It replaces Deepgram TTS:
 * free, instant and with no API key. Long text is spoken sentence by sentence,
 * because some browsers cut off long single utterances.
 */
export const ttsSupported = () => typeof window !== 'undefined' && 'speechSynthesis' in window;

let currentToken = 0;

const pickVoice = () => {
  const voices = window.speechSynthesis.getVoices() || [];
  const en = voices.filter((v) => /^en(-|_)/i.test(v.lang));
  return (
    en.find((v) => /natural|neural|google|samantha|aria|jenny/i.test(v.name)) ||
    en.find((v) => v.default) || en[0] || voices[0] || null
  );
};

const splitSentences = (text) =>
  (text.replace(/\s+/g, ' ').match(/[^.!?]+[.!?]*\s*/g) || [text])
    .map((s) => s.trim()).filter(Boolean);

/** Speak text. Resolves when finished or cancelled. */
export const speak = (text, { rate = 1.0, pitch = 1.0, onStart } = {}) =>
  new Promise((resolve) => {
    if (!ttsSupported() || !text) return resolve();
    stopSpeaking();
    const token = ++currentToken;
    const chunks = splitSentences(text);
    const voice = pickVoice();
    let i = 0;
    const next = () => {
      if (token !== currentToken || i >= chunks.length) return resolve();
      const u = new SpeechSynthesisUtterance(chunks[i++]);
      if (voice) u.voice = voice;
      u.rate = rate;
      u.pitch = pitch;
      if (i === 1 && onStart) u.onstart = onStart;
      u.onend = next;
      u.onerror = next;
      window.speechSynthesis.speak(u);
    };
    next();
  });

export const stopSpeaking = () => {
  currentToken++;
  if (ttsSupported()) window.speechSynthesis.cancel();
};

export const isSpeaking = () => ttsSupported() && window.speechSynthesis.speaking;

// Chrome loads voices asynchronously
if (ttsSupported()) {
  window.speechSynthesis.onvoiceschanged = () => {};
}
