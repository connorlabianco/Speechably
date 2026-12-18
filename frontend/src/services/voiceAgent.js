/**
 * Voice conversation with no Deepgram, built from browser and Gemini parts:
 *   microphone -> browser SpeechRecognition (free, on-device or browser-provided)
 *              -> Gemini via /api/chat with the user's own key (BYOK)
 *              -> browser speechSynthesis
 *
 * Turn-based: the microphone pauses while the agent talks, which avoids the
 * agent hearing itself. Works in Chrome, Edge and Safari. Firefox has no
 * SpeechRecognition, so start() throws a clear error there.
 *
 * start() keeps the old VoiceAgentService signature so the components change little.
 */
import { sendChatMessage, analyzeConversation, savePracticeHistory } from './api';
import { speak, stopSpeaking } from './tts';

export const speechRecognitionSupported = () =>
  typeof window !== 'undefined' && !!(window.SpeechRecognition || window.webkitSpeechRecognition);

const SEND_AFTER_SILENCE_MS = 1100;

export class VoiceAgentService {
  constructor() {
    this.active = false;
    this.speaking = false;
    this.busy = false;
    this.history = [];
    this.pending = '';
    this.timer = null;
    this.recognition = null;
    this.startedAt = null;
  }

  async start(analysisData, onTranscript, onAgentSpeaking, onAgentText, onError,
              mode = 'coach', onAnalysisComplete = null, onSaveComplete = null) {
    if (!speechRecognitionSupported()) {
      throw new Error('Voice mode needs a browser with speech recognition (Chrome, Edge or Safari). Text chat works everywhere.');
    }
    this.mode = mode;
    this.analysisData = analysisData;
    this.cb = { onTranscript, onAgentSpeaking, onAgentText, onError, onAnalysisComplete, onSaveComplete };
    this.history = [];
    this.startedAt = Date.now();

    // Ask for the microphone explicitly so the permission prompt is clear.
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    stream.getTracks().forEach((t) => t.stop());

    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    const rec = new SR();
    rec.lang = navigator.language && navigator.language.startsWith('en') ? navigator.language : 'en-US';
    rec.continuous = true;
    rec.interimResults = true;
    rec.onresult = (event) => this._onResult(event);
    rec.onerror = (e) => {
      if (e.error === 'no-speech' || e.error === 'aborted') return;
      if (e.error === 'not-allowed') {
        this.stop();
        this.cb.onError && this.cb.onError(new Error('Microphone permission was denied.'));
        return;
      }
      console.warn('Speech recognition error:', e.error);
    };
    rec.onend = () => {
      // Chrome ends recognition after silence; restart while the session is active.
      if (this.active && !this.speaking && !this.busy) this._listen();
    };
    this.recognition = rec;
    this.active = true;

    if (mode === 'practice') {
      await this._agentSay("Hi! I'm your practice partner. What would you like to talk about today?");
    } else {
      this._listen();
    }
  }

  _listen() {
    if (!this.recognition || !this.active) return;
    try { this.recognition.start(); } catch (e) { /* already started */ }
  }

  _pauseListening() {
    if (!this.recognition) return;
    try { this.recognition.stop(); } catch (e) { /* not running */ }
  }

  _onResult(event) {
    if (this.speaking || this.busy) return;
    let finalText = '';
    for (let i = event.resultIndex; i < event.results.length; i++) {
      if (event.results[i].isFinal) finalText += event.results[i][0].transcript;
    }
    if (finalText.trim()) {
      this.pending = `${this.pending} ${finalText}`.trim();
    }
    // Wait for a short silence before sending, so a mid-sentence pause doesn't split the turn.
    clearTimeout(this.timer);
    if (this.pending) {
      this.timer = setTimeout(() => this._sendTurn(), SEND_AFTER_SILENCE_MS);
    }
  }

  async _sendTurn() {
    const text = this.pending.trim();
    this.pending = '';
    if (!text || !this.active) return;
    this.history.push({ role: 'user', content: text });
    this.cb.onTranscript && this.cb.onTranscript(text);
    if (!this.active || this.ended) return; // the component may have ended the practice
    this.busy = true;
    this._pauseListening();
    try {
      const payload = { mode: this.mode, messages: this.history };
      const a = this.analysisData;
      if (this.mode === 'coach' && a) {
        if (a.id || a.analysis_id) payload.analysis_id = a.id || a.analysis_id;
        else payload.emotion_segments = a.emotion_segments || [];
      }
      const { response } = await sendChatMessage(payload);
      if (!this.active || this.ended) return;
      await this._agentSay(response);
    } catch (err) {
      this.cb.onError && this.cb.onError(err);
    } finally {
      this.busy = false;
      if (this.active && !this.ended) this._listen();
    }
  }

  async _agentSay(text) {
    this.history.push({ role: 'assistant', content: text });
    this.cb.onAgentText && this.cb.onAgentText(text);
    this.speaking = true;
    this._pauseListening();
    this.cb.onAgentSpeaking && this.cb.onAgentSpeaking(true);
    await speak(text);
    this.speaking = false;
    this.cb.onAgentSpeaking && this.cb.onAgentSpeaking(false);
    if (this.active && !this.busy && !this.ended) this._listen();
  }

  /** Practice mode: stop listening, analyze the conversation, save it, report the session id. */
  async endPractice() {
    if (this.ended) return null;
    this.ended = true;
    clearTimeout(this.timer);
    this._pauseListening();
    stopSpeaking();
    const duration = Math.floor((Date.now() - (this.startedAt || Date.now())) / 1000);
    const transcript = this.history.slice();
    const { analysis } = await analyzeConversation(transcript, duration);
    this.cb.onAnalysisComplete && this.cb.onAnalysisComplete(analysis);
    const saved = await savePracticeHistory(analysis, transcript, duration);
    this.cb.onSaveComplete && this.cb.onSaveComplete(saved.session_id);
    return saved.session_id;
  }

  getHistory() {
    return this.history.slice();
  }

  stop() {
    this.active = false;
    clearTimeout(this.timer);
    stopSpeaking();
    if (this.recognition) {
      this.recognition.onend = null;
      try { this.recognition.abort(); } catch (e) { /* ignore */ }
      this.recognition = null;
    }
  }
}
