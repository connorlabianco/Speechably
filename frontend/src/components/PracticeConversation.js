import React, { useState, useRef, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { VoiceAgentService, speechRecognitionSupported } from '../services/voiceAgent';
import { hasGeminiKey, useHasGeminiKey, requestGeminiKey } from '../services/geminiKey';
import Card from './layout/Card';
import '../styles/components/CoachChat.css';

const END_SIGNALS = [
  "that's all", 'thats all', "i'm done", 'im done', 'i am done', "let's end", 'lets end',
  'end conversation', 'wrap up', "we're done", 'were done', 'all done', 'conversation over',
  'end it', 'done talking', "that's it for today", 'thats it for today'
];

function PracticeConversation() {
  const navigate = useNavigate();
  const hasKey = useHasGeminiKey();
  const [chatHistory, setChatHistory] = useState([]);
  const [isVoiceActive, setIsVoiceActive] = useState(false);
  const [voiceStatus, setVoiceStatus] = useState('Ready');
  const [isEnding, setIsEnding] = useState(false);
  const chatMessagesRef = useRef(null);
  const agentRef = useRef(null);
  const endingRef = useRef(false);

  useEffect(() => {
    if (chatMessagesRef.current) {
      chatMessagesRef.current.scrollTop = chatMessagesRef.current.scrollHeight;
    }
  }, [chatHistory]);

  useEffect(() => () => agentRef.current && agentRef.current.stop(), []);

  const addMessage = (role, content, extra = {}) =>
    setChatHistory((prev) => [...prev, { role, content, ...extra }]);

  const isEndSignal = (text) => {
    const t = text.toLowerCase();
    return END_SIGNALS.some((s) => t.includes(s));
  };

  const finishConversation = async () => {
    const agent = agentRef.current;
    if (!agent || endingRef.current) return;
    const userTurns = agent.getHistory().filter((m) => m.role === 'user').length;
    if (userTurns < 1) {
      agent.stop();
      agentRef.current = null;
      setIsVoiceActive(false);
      setVoiceStatus('Ready');
      return;
    }
    endingRef.current = true;
    setIsEnding(true);
    setVoiceStatus('Analyzing your conversation...');
    try {
      await agent.endPractice();
    } catch (err) {
      console.error('Practice analysis failed:', err);
      addMessage('ai', err.message || 'Could not analyze the conversation. Please try again.', { isError: true });
      setVoiceStatus('Analysis failed');
      endingRef.current = false;
      setIsEnding(false);
    } finally {
      agent.stop();
      agentRef.current = null;
      setIsVoiceActive(false);
    }
  };

  const startConversation = async () => {
    if (!hasGeminiKey()) {
      requestGeminiKey();
      return;
    }
    setChatHistory([]);
    endingRef.current = false;
    setIsEnding(false);
    setVoiceStatus('Starting microphone...');
    const agent = new VoiceAgentService();
    agentRef.current = agent;
    try {
      await agent.start(
        null,
        (transcript) => {
          addMessage('user', transcript);
          if (isEndSignal(transcript)) finishConversation();
        },
        (speaking) => setVoiceStatus(speaking ? 'Partner is speaking...' : 'Listening... speak now'),
        (agentText) => addMessage('ai', agentText),
        (error) => {
          console.error('Voice error:', error);
          addMessage('ai', error.message || 'Voice connection error. Please try again.', { isError: true });
        },
        'practice',
        () => setVoiceStatus('Saving to your history...'),
        (sessionId) => {
          setVoiceStatus('Saved - opening your feedback...');
          if (sessionId) navigate(`/practice-analysis/${sessionId}`);
        }
      );
      setIsVoiceActive(true);
    } catch (error) {
      console.error('Failed to start practice:', error);
      agentRef.current = null;
      setVoiceStatus('Could not start');
      addMessage('ai', error.message || 'Could not start voice mode. Check microphone permissions.', { isError: true });
    }
  };

  const resetConversation = () => {
    if (agentRef.current) agentRef.current.stop();
    agentRef.current = null;
    setIsVoiceActive(false);
    setChatHistory([]);
    setVoiceStatus('Ready');
  };

  const supported = speechRecognitionSupported();

  return (
    <Card className="coach-chat-card">
      <div className="chat-container">
        <div className="chat-messages" ref={chatMessagesRef}>
          {chatHistory.length === 0 && (
            <div className="chat-message ai-message">
              <div className="ai-avatar">💬</div>
              <div className="message-content">
                Welcome to Practice Conversation! This is a safe space to practice your conversational skills.
                When you're ready to finish, say "that's all" or press End, and I'll share feedback on how you did.
                {!supported && ' Note: your browser has no speech recognition. Please use Chrome, Edge or Safari for voice practice.'}
              </div>
            </div>
          )}
          {chatHistory.map((msg, index) => (
            <div
              key={index}
              className={`chat-message ${msg.role === 'user' ? 'user-message' : 'ai-message'} ${msg.isError ? 'error-message' : ''}`}
            >
              {msg.role === 'ai' && <div className="ai-avatar">💬</div>}
              <div className="message-content">{msg.content}</div>
              {msg.role === 'user' && <div className="user-avatar">👤</div>}
            </div>
          ))}
        </div>

        {!hasKey ? (
          <div className="key-needed-prompt">
            <p>{'Practice conversation is powered by Gemini, so it needs your own key. Add one to start talking.'}</p>
            <button type="button" className="btn-primary" onClick={requestGeminiKey}>Add your Gemini key</button>
            <p className="voice-hint">It is free from Google AI Studio and stays in your browser. Your analysis, timeline and feedback work without it.</p>
          </div>
        ) : (
        <div className="chat-input-container">
          <div className="voice-controls">
            <div className="voice-status">
              Status: <span className={isVoiceActive ? 'active' : ''}>{voiceStatus}</span>
            </div>
            {!isVoiceActive ? (
              <button type="button" className="voice-start-button" onClick={startConversation}
                      disabled={!supported || isEnding}>
                🎤 Start Practice Conversation
              </button>
            ) : (
              <button type="button" className="voice-stop-button" onClick={finishConversation} disabled={isEnding}>
                ⏹️ End & Get Feedback
              </button>
            )}
            <p className="voice-hint">
              Your browser transcribes your speech (Chrome uses Google's speech service), replies come from Gemini with your own key, and your browser reads them aloud.
            </p>
            {chatHistory.length > 0 && !isVoiceActive && !isEnding && (
              <button type="button" className="reset-button" onClick={resetConversation} style={{ marginTop: '0.5rem' }}>
                Reset Conversation
              </button>
            )}
          </div>
        </div>
        )}
      </div>
    </Card>
  );
}

export default PracticeConversation;
