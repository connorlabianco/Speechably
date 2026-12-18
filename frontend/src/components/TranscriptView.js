import React, { useState } from 'react';
import Card from './layout/Card';
import '../styles/components/TranscriptView.css';

function TranscriptView({ transcriptionData }) {
  const [viewMode, setViewMode] = useState('paragraph');
  
  if (!transcriptionData || transcriptionData.length === 0) {
    return (
      <Card className="transcript-card">
        <div className="transcript-placeholder">
          <p>No transcription data available.</p>
        </div>
      </Card>
    );
  }
  
  const sortedData = [...transcriptionData].sort((a, b) => a.start - b.start);
  
  const formatTime = (seconds) => {
    const minutes = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${minutes.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;
  };
  
  const getParagraphText = () => {
    return sortedData.map((segment, index) => {
      const text = segment.text.trim();
      if (!text) return null;
      
      let formattedText;
      if (segment.wps > 3.0) {
        formattedText = <strong key={index}>{text} </strong>;
      } else if (segment.wps < 2.0) {
        formattedText = <em key={index}>{text} </em>;
      } else {
        formattedText = <span key={index}>{text} </span>;
      }
      
      return formattedText;
    });
  };
  
  const getEmotionColor = (emotion) => {
    const emotionColors = {
      energized: "#06d6a0",
      animated: "#7cfc00",
      calm: "#6495ed",
      steady: "#d3d3d3",
      subdued: "#b0c4de",
      flat: "#708090",
      tense: "#ff7f50",
      unknown: "#ffffff"
    };
    return emotionColors[emotion] || "#d3d3d3";
  };
  
  return (
    <Card className="transcript-card">
      <div className="transcript-header">
        <div className="view-mode-selector">
          <button 
            className={`view-mode-btn ${viewMode === 'paragraph' ? 'active' : ''}`}
            onClick={() => setViewMode('paragraph')}
          >
            Paragraph View
          </button>
          <button 
            className={`view-mode-btn ${viewMode === 'timeline' ? 'active' : ''}`}
            onClick={() => setViewMode('timeline')}
          >
            Timeline View
          </button>
        </div>
        
        {viewMode === 'paragraph' && (
          <div className="transcript-legend">
            <div className="legend-item">
              <span className="legend-indicator normal">Normal</span>
              <span className="legend-indicator fast">Too Fast</span>
              <span className="legend-indicator slow">Too Slow</span>
            </div>
          </div>
        )}
      </div>
      
      <div className="transcript-content">
        {viewMode === 'paragraph' ? (
          <div className="transcript-paragraph">
            {getParagraphText()}
          </div>
        ) : (
          <div className="transcript-timeline">
            {sortedData.map((segment, index) => (
              <div 
                key={index} 
                className={`transcript-segment ${
                  segment.wps > 3.0 ? 'too-fast' : 
                  segment.wps < 2.0 ? 'too-slow' : 'normal-speed'
                }`}
              >
                <div className="segment-header">
                  <span className="segment-time">
                    {formatTime(segment.start)} - {formatTime(segment.end)}
                  </span>
                  <div className="segment-metrics">
                    <span className="segment-emotion" style={{
                      backgroundColor: getEmotionColor(segment.emotion)
                    }}>
                      {segment.emotion}
                    </span>
                    {segment.status === 'incongruent' && (
                      <span className="segment-emotion" title="Tone and words disagree here"
                            style={{ backgroundColor: '#f72585', color: 'white' }}>
                        tone ≠ words
                      </span>
                    )}
                    <span className={`segment-wps ${
                      segment.wps > 3.0 ? 'too-fast' : 
                      segment.wps < 2.0 ? 'too-slow' : 'normal-speed'
                    }`}>
                      {(segment.wps || 0).toFixed(1)} WPS
                      {segment.wps > 3.0 && " (too fast)"}
                      {segment.wps < 2.0 && " (too slow)"}
                    </span>
                  </div>
                </div>
                <div className="segment-text">
                  {segment.text}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </Card>
  );
}

export default TranscriptView;
