import React, { useState, useRef, useEffect } from 'react';
import { sendChatMessage } from '../services/api';
import { useHasGeminiKey, requestGeminiKey } from '../services/geminiKey';
import { VoiceAgentService, speechRecognitionSupported } from '../services/voiceAgent';
import { speak, stopSpeaking, ttsSupported } from '../services/tts';
import Card from './layout/Card';
import '../styles/components/CoachChat.css';

const GREETING = { role: 'ai', content: "👋 I'm your AI speech coach. Choose text or voice mode to get started!" };

function CoachChat({ emotionSegments, analysisData }) {
  const hasKey = useHasGeminiKey();
  const [chatHistory, setChatHistory] = useState([GREETING]);
  const [message, setMessage] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [isVoiceMode, setIsVoiceMode] = useState(false);
  const [isVoiceActive, setIsVoiceActive] = useState(false);
  const [voiceStatus, setVoiceStatus] = useState('Ready');
  const [audioResponseEnabled, setAudioResponseEnabled] = useState(false);
  const chatMessagesRef = useRef(null);
  const voiceAgentRef = useRef(null);

  useEffect(() => {
    if (chatMessagesRef.current) {
      chatMessagesRef.current.scrollTop = chatMessagesRef.current.scrollHeight;
    }
  }, [chatHistory]);

  useEffect(() => () => {
    if (voiceAgentRef.current) voiceAgentRef.current.stop();
    stopSpeaking();
  }, []);

  const analysisId = analysisData && (analysisData.id || analysisData.analysis_id);

  const handleSendMessage = async (e) => {
    if (e) e.preventDefault();
    if (!message.trim() || isLoading) return;
    const userMessage = { role: 'user', content: message.trim() };
    const nextHistory = [...chatHistory, userMessage];
    setChatHistory(nextHistory);
    setMessage('');
    setIsLoading(true);
    try {
      const messages = nextHistory
        .filter((m) => m !== GREETING && !m.isError)
        .map((m) => ({ role: m.role === 'user' ? 'user' : 'assistant', content: m.content }));
      const payload = { mode: 'coach', messages };
      if (analysisId) payload.analysis_id = analysisId;
      else payload.emotion_segments = emotionSegments || [];
      const response = await sendChatMessage(payload);
      setChatHistory((prev) => [...prev, { role: 'ai', content: response.response }]);
      if (audioResponseEnabled) speak(response.response);
    } catch (error) {
      setChatHistory((prev) => [...prev, {
        role: 'ai', isError: true,
        content: error.message || "I'm having trouble connecting right now. Please try again later.",
      }]);
    } finally {
      setIsLoading(false);
    }
  };

  const startVoiceAgent = async () => {
    setVoiceStatus('Starting microphone...');
    const agent = new VoiceAgentService();
    voiceAgentRef.current = agent;
    try {
      await agent.start(
        analysisData,
        (transcript) => setChatHistory((prev) => [...prev, { role: 'user', content: transcript }]),
        (speaking) => setVoiceStatus(speaking ? 'Coach is speaking...' : 'Listening... speak now'),
        (agentText) => setChatHistory((prev) => [...prev, { role: 'ai', content: agentText }]),
        (error) => {
          console.error('Voice error:', error);
          setChatHistory((prev) => [...prev, {
            role: 'ai', isError: true, content: error.message || 'Voice connection error. Please try again.',
          }]);
        },
        'coach'
      );
      setIsVoiceActive(true);
      setVoiceStatus('Listening... speak now');
      setChatHistory((prev) => [...prev, {
        role: 'ai', content: 'Voice mode active! I can see your speech analysis. What would you like to know?',
      }]);
    } catch (error) {
      voiceAgentRef.current = null;
      setVoiceStatus('Could not start');
      setChatHistory((prev) => [...prev, {
        role: 'ai', isError: true, content: error.message || 'Could not start voice mode. Check microphone permissions.',
      }]);
    }
  };

  const stopVoiceAgent = () => {
    if (voiceAgentRef.current) voiceAgentRef.current.stop();
    voiceAgentRef.current = null;
    setIsVoiceActive(false);
    setVoiceStatus('Ready');
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSendMessage(e);
    }
  };

  const resetChat = () => {
    if (isVoiceActive) stopVoiceAgent();
    stopSpeaking();
    setChatHistory([GREETING]);
  };

  const handleModeChange = (voiceMode) => {
    if (isVoiceActive) stopVoiceAgent();
    stopSpeaking();
    setChatHistory([GREETING]);
    setIsVoiceMode(voiceMode);
  };

  const suggestedQuestions = [
    'Where did my tone not match my words?',
    'How can I improve my speaking pace?',
    'What should I do to sound more confident?',
    'What vocal exercises would help me?',
    'How can I eliminate filler words?'
  ];

  return (
    <Card className="coach-chat-card">
      <div className="chat-container">
        <div className="chat-messages" ref={chatMessagesRef}>
          {chatHistory.map((msg, index) => (
            <div
              key={index}
              className={`chat-message ${msg.role === 'user' ? 'user-message' : 'ai-message'} ${msg.isError ? 'error-message' : ''}`}
            >
              {msg.role === 'ai' && <div className="ai-avatar">🧠</div>}
              <div className="message-content">{msg.content}</div>
              {msg.role === 'user' && <div className="user-avatar">👤</div>}
            </div>
          ))}
          {isLoading && (
            <div className="chat-message ai-message loading-message">
              <div className="ai-avatar">🧠</div>
              <div className="message-content">
                <div className="typing-indicator"><span></span><span></span><span></span></div>
              </div>
            </div>
          )}
        </div>

        {hasKey && !isVoiceMode && (
          <div className="suggested-questions">
            <h4>Try asking:</h4>
            <div className="question-buttons">
              {suggestedQuestions.map((q) => (
                <button key={q} className="question-button" onClick={() => setMessage(q)}>{q}</button>
              ))}
            </div>
          </div>
        )}

        {!hasKey ? (
          <div className="key-needed-prompt">
            <p>{'The coach chat uses Gemini, so it needs your own key. Add one to ask questions about this analysis.'}</p>
            <button type="button" className="btn-primary" onClick={requestGeminiKey}>Add your Gemini key</button>
            <p className="voice-hint">It is free from Google AI Studio and stays in your browser. Your analysis, timeline and feedback work without it.</p>
          </div>
        ) : (
        <div className="chat-input-container">
          <div className="mode-toggle">
            <button type="button" className={`mode-button ${!isVoiceMode ? 'active' : ''}`}
                    onClick={() => handleModeChange(false)} disabled={isVoiceActive}>⌨️ Text</button>
            <button type="button" className={`mode-button ${isVoiceMode ? 'active' : ''}`}
                    onClick={() => handleModeChange(true)} disabled={isVoiceActive || !speechRecognitionSupported()}
                    title={speechRecognitionSupported() ? '' : 'Voice mode needs Chrome, Edge or Safari'}>
              🎤 Voice
            </button>
          </div>

          {!isVoiceMode && (
            <form onSubmit={handleSendMessage}>
              <textarea
                className="chat-input"
                value={message}
                onChange={(e) => setMessage(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Ask your AI coach a question..."
                disabled={isLoading}
                rows={2}
              />
              <div className="chat-buttons">
                <button type="button" className="reset-button" onClick={resetChat}>Reset</button>
                {ttsSupported() && (
                  <button
                    type="button"
                    className={`audio-toggle-button ${audioResponseEnabled ? 'active' : ''}`}
                    onClick={() => {
                      if (audioResponseEnabled) stopSpeaking();
                      setAudioResponseEnabled(!audioResponseEnabled);
                    }}
                    title={audioResponseEnabled ? 'Disable spoken replies' : 'Read replies aloud'}
                  >
                    {audioResponseEnabled ? '🔊' : '🔇'} Audio
                  </button>
                )}
                <button type="submit" className="send-button" disabled={isLoading || !message.trim()}>Send</button>
              </div>
            </form>
          )}

          {isVoiceMode && (
            <div className="voice-controls">
              <div className="voice-status">
                Status: <span className={isVoiceActive ? 'active' : ''}>{voiceStatus}</span>
              </div>
              {!isVoiceActive ? (
                <button type="button" className="voice-start-button" onClick={startVoiceAgent}>
                  🎤 Start Voice Conversation
                </button>
              ) : (
                <button type="button" className="voice-stop-button" onClick={stopVoiceAgent}>
                  ⏹️ Stop Voice Conversation
                </button>
              )}
              <p className="voice-hint">
                {isVoiceActive
                  ? 'Speak naturally. The mic pauses while the coach talks.'
                  : 'Click to start a voice conversation with your coach'}
              </p>
            </div>
          )}
        </div>
        )}
      </div>
    </Card>
  );
}

export default CoachChat;
