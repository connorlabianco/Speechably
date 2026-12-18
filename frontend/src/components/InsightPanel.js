import React, { useState, useEffect } from 'react';
import ReactMarkdown from 'react-markdown';
import Card from './layout/Card';
import { speak, stopSpeaking, ttsSupported } from '../services/tts';
import '../styles/components/InsightPanel.css';

const SECTIONS = ['summary', 'strengths', 'improvements', 'tips'];

function sectionText(analysis, section) {
  if (!analysis) return '';
  const tips = (analysis.coaching_tips || []).map((t, i) =>
    `Tip ${i + 1}: ${typeof t === 'string' ? t : (t && t.tip) || ''}`);
  switch (section) {
    case 'summary': return analysis.summary ? `Summary. ${analysis.summary}` : '';
    case 'strengths': return (analysis.strengths || []).length ? `Your strengths include: ${analysis.strengths.join('. ')}` : '';
    case 'improvements': return (analysis.improvement_areas || []).length ? `Areas for improvement: ${analysis.improvement_areas.join('. ')}` : '';
    case 'tips': return tips.length ? `Here are some coaching tips. ${tips.join('. ')}` : '';
    default: return '';
  }
}

function InsightPanel({ geminiAnalysis, emotionMetrics, speechClarity, affect }) {
  // Which section is being read aloud (browser text-to-speech, no API needed)
  const [playing, setPlaying] = useState(null);
  const [audioError, setAudioError] = useState({});

  const hasGeminiAnalysis = geminiAnalysis && Object.keys(geminiAnalysis).length > 0 && !!geminiAnalysis.summary;
  const hasEmotionMetrics = emotionMetrics && Object.keys(emotionMetrics).length > 0;
  const hasSpeechClarity = speechClarity && Object.keys(speechClarity).length > 0;
  const hasApiError = geminiAnalysis && geminiAnalysis.summary &&
    geminiAnalysis.summary.includes('Gemini could not write feedback');
  const affectSummary = affect && affect.summary;
  const conflicts = (affectSummary && affectSummary.top_conflicts) || [];

  const audioState = SECTIONS.reduce((acc, s) => {
    acc[s] = { isLoading: false, audioUrl: playing === s ? 'tts' : null, error: audioError[s] || null };
    return acc;
  }, {});

  const handlePlayAudio = async (section) => {
    const text = sectionText(geminiAnalysis, section);
    if (!ttsSupported() || !text) {
      setAudioError((e) => ({ ...e, [section]: ttsSupported() ? 'Nothing to read for this section' : 'Your browser cannot read text aloud' }));
      return;
    }
    setAudioError((e) => ({ ...e, [section]: null }));
    setPlaying(section);
    await speak(text);
    setPlaying((p) => (p === section ? null : p));
  };

  const handleStopAudio = () => {
    stopSpeaking();
    setPlaying(null);
  };

  useEffect(() => () => stopSpeaking(), []);

  // Helper function to render audio button for a section
  const renderAudioButton = (section) => {
    const state = audioState[section];
    const isPlaying = state.audioUrl !== null;
    
    return (
      <button 
        className="audio-play-button"
        onClick={() => isPlaying ? handleStopAudio() : handlePlayAudio(section)}
        disabled={state.isLoading}
        title={isPlaying ? "Stop audio" : `Play audio narration of ${section}`}
      >
        {state.isLoading ? (
          <span className="audio-loading">⏳</span>
        ) : isPlaying ? (
          <span className="audio-stop">⏸️</span>
        ) : (
          <span className="audio-play">🔊</span>
        )}
      </button>
    );
  };
  
  if (!hasGeminiAnalysis && !hasEmotionMetrics) {
    return (
      <div className="insights-placeholder">
        <p>No insight data available.</p>
      </div>
    );
  }
  
  return (
    <div className="insight-panel">
      {hasApiError && (
        <Card className="error-card">
          <h3>AI Analysis Unavailable</h3>
          <div className="error-message">
            <p>Gemini could not write feedback for this recording. Common causes are an
              exhausted free-tier quota or a temporary outage. The charts, transcript and
              voice-vs-words results below are still valid.</p>
            <p>Check your key under 🔑 in the header, wait a minute, and analyze again.</p>
          </div>
        </Card>
      )}
      
      {hasGeminiAnalysis && (
        <Card className="summary-card">
          <div className="summary-header">
            <h3>Summary</h3>
            {renderAudioButton('summary')}
          </div>
          {audioState.summary.error && (
            <div className="audio-error">
              <small>{audioState.summary.error}</small>
            </div>
          )}
          <p className="summary-text">{geminiAnalysis.summary}</p>
        </Card>
      )}
      
      {affectSummary && affectSummary.utterances > 0 && (
        <Card className="alignment-card">
          <h3>Voice vs. Words</h3>
          {geminiAnalysis && geminiAnalysis.delivery_alignment && (
            <p className="summary-text">{geminiAnalysis.delivery_alignment}</p>
          )}
          <p className="alignment-stat">
            Tone and words clearly disagreed for{' '}
            <strong>{Math.round((affectSummary.incongruent_share || 0) * 100)}%</strong> of your analysed speaking time.
          </p>
          {conflicts.length > 0 ? (
            <ul className="conflict-list">
              {conflicts.map((c, i) => (
                <li key={i} className={`conflict-item conflict-${c.type}`}>
                  <span className="conflict-time">
                    {Math.floor(c.start / 60)}:{String(Math.floor(c.start % 60)).padStart(2, '0')}
                  </span>
                  <div>
                    <div className="conflict-quote">“{c.text}”</div>
                    <div className="conflict-message">{c.message}</div>
                  </div>
                </li>
              ))}
            </ul>
          ) : (
            <p className="alignment-note">No reliable mismatches were found. Your tone supported your words.</p>
          )}
          <p className="alignment-note">
            The voice is scored by an audio-only model and the words by Gemini reading only the transcript.
            A mismatch is reported only when both signals were reliable. Short or purely factual sentences are not
            counted as conflicts.
          </p>
        </Card>
      )}

      <div className="insights-grid">
        {hasGeminiAnalysis && (
          <>
            <Card className="strengths-card">
              <h3>Strengths</h3>
              <ul className="strength-list">
                {(geminiAnalysis.strengths || []).map((strength, index) => (
                  <li key={index} className="strength-item">
                    <span className="strength-icon">🌟</span>
                    <span className="strength-text">{strength}</span>
                  </li>
                ))}
              </ul>
            </Card>
            
            <Card className="improvement-card">
              <h3>Areas for Improvement</h3>
              <ul className="improvement-list">
                {(geminiAnalysis.improvement_areas || []).map((area, index) => (
                  <li key={index} className="improvement-item">
                    <span className="improvement-icon">🔍</span>
                    <span className="improvement-text">{area}</span>
                  </li>
                ))}
              </ul>
            </Card>
          </>
        )}
      </div>
      
      <div className="metrics-section">
        {hasSpeechClarity && (
          <Card className="metrics-card">
            <h3>Speech Metrics</h3>
            <div className="metrics-grid">
              <div className="metric-item">
                <span className="metric-label">Average Speaking Rate</span>
                <span className="metric-value">
                  {speechClarity.avg_wps} WPS
                  <span className={`metric-indicator ${
                    speechClarity.avg_wps > 3.0 ? 'warning' : 
                    speechClarity.avg_wps < 2.0 ? 'caution' : 'good'
                  }`}>
                    {speechClarity.avg_wps > 3.0 ? '(Too Fast)' : 
                     speechClarity.avg_wps < 2.0 ? '(Too Slow)' : '(Good)'}
                  </span>
                </span>
              </div>
              
              <div className="metric-item">
                <span className="metric-label">Speaking Rate Variation</span>
                <span className="metric-value">
                  {speechClarity.wps_variation?.toFixed(2) || "0.00"} WPS
                  <span className={`metric-indicator ${
                    speechClarity.wps_variation < 0.3 ? 'caution' :
                    speechClarity.wps_variation > 0.7 ? 'warning' : 'good'
                  }`}>
                    {speechClarity.wps_variation < 0.3 ? '(Low Variation)' : 
                     speechClarity.wps_variation > 0.7 ? '(High Variation)' : '(Good)'}
                  </span>
                </span>
              </div>
              
              <div className="metric-item">
                <span className="metric-label">Clarity Score</span>
                <span className="metric-value">
                  {speechClarity.clarity_score}/100
                  <span className={`metric-indicator ${
                    speechClarity.clarity_score < 50 ? 'caution' :
                    speechClarity.clarity_score > 80 ? 'good' : 'neutral'
                  }`}>
                    {speechClarity.clarity_score < 50 ? '(Needs Improvement)' : 
                     speechClarity.clarity_score > 80 ? '(Excellent)' : '(Good)'}
                  </span>
                </span>
              </div>
              
              <div className="metric-item">
                <span className="metric-label">Total Words</span>
                <span className="metric-value">{speechClarity.total_words || 0}</span>
              </div>
            </div>
          </Card>
        )}
        
        {hasEmotionMetrics && (
          <Card className="emotion-metrics-card">
            <h3>Emotion Metrics</h3>
            <div className="metrics-grid">
              <div className="metric-item">
                <span className="metric-label">Main Delivery Style</span>
                <span className="metric-value">{emotionMetrics.main_emotion}</span>
              </div>
              
              <div className="metric-item">
                <span className="metric-label">Emotional Range</span>
                <span className="metric-value">
                  {emotionMetrics.emotion_diversity} emotions
                  <span className={`metric-indicator ${
                    emotionMetrics.emotion_diversity < 2 ? 'caution' :
                    emotionMetrics.emotion_diversity > 4 ? 'good' : 'neutral'
                  }`}>
                    {emotionMetrics.emotion_diversity < 2 ? '(Limited)' : 
                     emotionMetrics.emotion_diversity > 4 ? '(Diverse)' : '(Moderate)'}
                  </span>
                </span>
              </div>
              
              <div className="metric-item">
                <span className="metric-label">Emotion Consistency</span>
                <span className="metric-value">
                  {emotionMetrics.main_emotion_percentage}%
                  <span className={`metric-indicator ${
                    emotionMetrics.main_emotion_percentage > 80 ? 'caution' :
                    emotionMetrics.main_emotion_percentage < 40 ? 'warning' : 'good'
                  }`}>
                    {emotionMetrics.main_emotion_percentage > 80 ? '(Very Consistent)' : 
                     emotionMetrics.main_emotion_percentage < 40 ? '(Highly Variable)' : '(Balanced)'}
                  </span>
                </span>
              </div>
              
              <div className="metric-item">
                <span className="metric-label">Emotion Transitions</span>
                <span className="metric-value">
                  {Array.isArray(emotionMetrics.transitions) ? emotionMetrics.transitions.length : 0}
                </span>
              </div>
            </div>
          </Card>
        )}
      </div>
      
      {hasGeminiAnalysis && geminiAnalysis.coaching_tips && geminiAnalysis.coaching_tips.length > 0 ? (
        <Card className="coaching-tips-card">
          <div className="card-header-with-audio">
            <h3>Coaching Tips</h3>
            {renderAudioButton('tips')}
          </div>
          {audioState.tips.error && (
            <div className="audio-error">
              <small>{audioState.tips.error}</small>
            </div>
          )}
          <div className="coaching-tips">
            {geminiAnalysis.coaching_tips.map((tip, index) => {
              const tipText = tip && typeof tip === 'object'
                ? tip.tip || JSON.stringify(tip)
                : tip;
              
              return (
                <div key={index} className="coaching-tip">
                  <span className="tip-number">{index + 1}</span>
                  <div className="tip-text">
                    <ReactMarkdown>{tipText}</ReactMarkdown>
                  </div>
                </div>
              );
            })}
          </div>
        </Card>
      ) : !hasApiError && (
        <Card className="coaching-tips-card">
          <h3>Coaching Tips</h3>
          <div className="coaching-tips">
            <div className="coaching-tip">
              <span className="tip-number">1</span>
              <p className="tip-text">Practice maintaining a consistent speaking rate between 2-3 words per second for optimal clarity.</p>
            </div>
            <div className="coaching-tip">
              <span className="tip-number">2</span>
              <p className="tip-text">Record yourself regularly and review your emotional patterns to develop greater emotional range.</p>
            </div>
            <div className="coaching-tip">
              <span className="tip-number">3</span>
              <p className="tip-text">Join a speaking club or group to get regular feedback on your delivery and presentation skills.</p>
            </div>
          </div>
        </Card>
      )}
    </div>
  );
}

export default InsightPanel;
