/**
 * API Service for Speechably.
 * In production the Flask app serves this bundle, so the API is same-origin at /api.
 */
import { getGeminiKey, requestGeminiKey } from './geminiKey';

export const API_BASE_URL = process.env.REACT_APP_API_URL || '/api';

export class ApiError extends Error {
  constructor(message, status, code) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

/** fetch wrapper: cookies, the BYOK Gemini key header, JSON errors. */
export const apiFetch = async (path, { json, gemini = false, ...opts } = {}) => {
  const headers = { ...(opts.headers || {}) };
  if (json !== undefined) {
    headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(json);
  }
  if (gemini === 'optional') {
    // Keyless mode: send the key if the user has one, never prompt for it.
    const key = getGeminiKey();
    if (key) headers['X-Gemini-Key'] = key;
  } else if (gemini) {
    const key = getGeminiKey();
    if (!key) {
      requestGeminiKey();
      throw new ApiError('Add your Gemini API key first (it is free from Google AI Studio).', 401, 'missing_key');
    }
    headers['X-Gemini-Key'] = key;
  }
  const response = await fetch(`${API_BASE_URL}${path}`, { credentials: 'include', ...opts, headers });
  let data = null;
  try { data = await response.json(); } catch (e) { /* non-JSON */ }
  if (!response.ok) {
    const code = data && data.code;
    if (code === 'missing_key' || code === 'invalid_key') requestGeminiKey();
    throw new ApiError((data && data.error) || `Request failed (${response.status})`, response.status, code);
  }
  return data;
};

export const getAuthConfig = () => apiFetch('/auth-config').catch(() => ({ google_enabled: false }));

export const getCurrentUser = async () => {
  try {
    return await apiFetch('/user');
  } catch (e) {
    return null;
  }
};

export const guestLogin = () => apiFetch('/guest-login', { method: 'POST' });

export const logout = () => apiFetch('/logout', { method: 'POST' });

export const checkGeminiKey = () => apiFetch('/key/check', { method: 'POST', gemini: true });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/**
 * Upload a recording and wait for the background analysis job.
 * onProgress({message, progress}) is called while polling.
 * Resolves to the same result shape the old synchronous endpoint returned.
 */
export const uploadVideo = async (formData, onProgress) => {
  const { job_id: jobId } = await apiFetch('/upload', { method: 'POST', body: formData, gemini: 'optional' });
  let delay = 1000;
  const deadline = Date.now() + 20 * 60 * 1000;
  let failures = 0;
  for (;;) {
    if (Date.now() > deadline) throw new ApiError('Analysis timed out. Check your history before retrying.', 408);
    await sleep(delay);
    delay = Math.min(delay * 1.3, 4000);
    let job;
    try {
      job = await apiFetch(`/jobs/${jobId}`);
      failures = 0;
    } catch (e) {
      if (e.status === 404) throw new ApiError('The analysis job was lost (the server may have restarted). Please retry.', 404);
      if (++failures >= 4 || (e.status && e.status < 500)) throw e;
      continue;
    }
    if (onProgress) onProgress({ message: job.message, progress: job.progress, queue: job.queue_position });
    if (job.state === 'done') return job.result;
    if (job.state === 'error') throw new ApiError(job.error || 'Analysis failed', job.status);
  }
};

/**
 * Chat with Gemini. Either {messages, analysis_id, mode} or legacy {message, emotion_segments}.
 * mode: 'coach' (about an analysis) or 'practice' (conversation partner).
 */
export const sendChatMessage = (data) => apiFetch('/chat', { method: 'POST', json: data, gemini: true });

export const analyzeConversation = (transcript, durationSeconds) =>
  apiFetch('/analyze-conversation', {
    method: 'POST', gemini: true,
    json: { conversation_transcript: transcript, duration_seconds: durationSeconds },
  });

export const savePracticeHistory = (analysis, transcript, durationSeconds) =>
  apiFetch('/save-practice-history', {
    method: 'POST',
    json: { analysis, conversation_transcript: transcript, duration_seconds: durationSeconds },
  });

export const getAnalyses = () => apiFetch('/dashboard');

export const getAnalysisById = async (analysisId) => (await apiFetch(`/analysis/${analysisId}`)).analysis;

export const getPracticeSessions = () => apiFetch('/practice-history');

export const getPracticeSessionById = async (sessionId) =>
  (await apiFetch(`/practice-session/${sessionId}`)).session;

export const checkApiHealth = async () => {
  try {
    await apiFetch('/healthcheck');
    return true;
  } catch (e) {
    return false;
  }
};
