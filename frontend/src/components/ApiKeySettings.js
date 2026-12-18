import React, { useEffect, useState } from 'react';
import {
  getGeminiKey, setGeminiKey, isRemembered, onGeminiKeyChange
} from '../services/geminiKey';
import { checkGeminiKey } from '../services/api';
import { useAuth } from '../contexts/AuthContext';
import { useCapabilities, KEYLESS_NOTE } from '../services/capabilities';
import '../styles/components/ApiKeySettings.css';

/**
 * Header button and dialog for the user's own Gemini API key (BYOK).
 * Opens itself when any API call needs a key (the speechably:need-key event).
 */
function ApiKeySettings() {
  const { isAuthenticated } = useAuth();
  const caps = useCapabilities();
  const keyless = !!(caps && caps.keyless);
  const [open, setOpen] = useState(false);
  const [value, setValue] = useState(getGeminiKey());
  const [remember, setRemember] = useState(isRemembered());
  const [hasKey, setHasKey] = useState(!!getGeminiKey());
  const [status, setStatus] = useState(null);

  useEffect(() => {
    const openDialog = () => {
      setValue(getGeminiKey());
      setStatus(null);
      setOpen(true);
    };
    window.addEventListener('speechably:need-key', openDialog);
    const off = onGeminiKeyChange((k) => setHasKey(!!k));
    return () => {
      window.removeEventListener('speechably:need-key', openDialog);
      off();
    };
  }, []);

  const save = async (e) => {
    e.preventDefault();
    setGeminiKey(value, remember);
    if (!value.trim()) {
      setStatus({ ok: true, text: 'Key removed.' });
      return;
    }
    if (!isAuthenticated) {
      setStatus({ ok: true, text: 'Saved. Sign in to start analyzing.' });
      setTimeout(() => setOpen(false), 900);
      return;
    }
    setStatus({ ok: null, text: 'Checking key...' });
    try {
      await checkGeminiKey();
      setStatus({ ok: true, text: 'Key works. You are all set.' });
      setTimeout(() => setOpen(false), 900);
    } catch (err) {
      if (err.code === 'quota') {
        setStatus({ ok: true, text: 'Key saved (quota is currently used up; it resets soon).' });
      } else {
        setStatus({ ok: false, text: err.message || 'Could not verify the key.' });
      }
    }
  };

  const remove = () => {
    setGeminiKey('');
    setValue('');
    setStatus({ ok: true, text: 'Key removed from this browser.' });
  };

  return (
    <>
      <button type="button" className={`btn-key ${hasKey ? 'has-key' : ''}`}
              onClick={() => { setValue(getGeminiKey()); setStatus(null); setOpen(true); }}
              title={hasKey ? 'Gemini key set' : (keyless ? 'Optional: add your own Gemini key' : 'Add your Gemini API key')}>
        🔑 {hasKey ? 'Key ✓' : (keyless ? 'Gemini key (optional)' : 'Add key')}
      </button>
      {open && (
        <div className="key-modal-backdrop" onMouseDown={(e) => e.target === e.currentTarget && setOpen(false)}>
          <form className="key-modal" onSubmit={save}>
            <h3>{keyless ? 'Your Gemini API key (optional)' : 'Your Gemini API key'}</h3>
            {keyless && <p className="key-keyless-note"><strong>{KEYLESS_NOTE}</strong></p>}
            <p>
              {keyless ? 'With a key, Speechably' : 'Speechably'} uses Google Gemini for transcription and coaching, with <strong>your own key</strong>.
              The free tier is enough for regular practice.{' '}
              <a href="https://aistudio.google.com/apikey" target="_blank" rel="noreferrer">Get a free key</a>.
            </p>
            <input
              type="password"
              className="key-input"
              placeholder="Paste your Gemini API key"
              value={value}
              onChange={(e) => setValue(e.target.value)}
              autoComplete="off"
              spellCheck="false"
              autoFocus
            />
            <label className="key-remember">
              <input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} />
              Remember on this device
            </label>
            <p className="key-privacy">
              The key stays in your browser and is sent only with your own requests. The server uses it for
              that request and never stores or logs it. Free-tier usage may be used by Google to improve its products.
            </p>
            {status && (
              <div className={`key-status ${status.ok === false ? 'bad' : status.ok ? 'good' : ''}`}>{status.text}</div>
            )}
            <div className="key-actions">
              {hasKey && <button type="button" className="btn-secondary" onClick={remove}>Remove</button>}
              <button type="button" className="btn-secondary" onClick={() => setOpen(false)}>Cancel</button>
              <button type="submit" className="btn-primary">Save</button>
            </div>
          </form>
        </div>
      )}
    </>
  );
}

export default ApiKeySettings;
