import React, { useState, useRef } from 'react';
import { uploadVideo } from '../services/api';
import { hasGeminiKey, requestGeminiKey } from '../services/geminiKey';
import { getCapabilities, useCapabilities, KEYLESS_NOTE } from '../services/capabilities';
import Loading from './layout/Loading';
import '../styles/components/VideoUploader.css';

function VideoUploader({ onUploadStart, onUploadSuccess, onUploadError, isLoading }) {
  const [file, setFile] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [progress, setProgress] = useState(null);
  const fileInputRef = useRef(null);
  const caps = useCapabilities();
  
  const handleFileChange = (e) => {
    if (e.target.files.length > 0) {
      setFile(e.target.files[0]);
    }
  };
  
  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };
  
  const handleDragLeave = () => {
    setIsDragging(false);
  };
  
  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    
    if (e.dataTransfer.files.length > 0) {
      setFile(e.dataTransfer.files[0]);
    }
  };
  
  const handleUpload = async () => {
    if (!file) return;
    if (!hasGeminiKey() && !(await getCapabilities()).keyless) {
      requestGeminiKey();
      return;
    }

    try {
      onUploadStart();
      setProgress({ message: 'Uploading', progress: 0 });

      const formData = new FormData();
      formData.append('file', file);

      const data = await uploadVideo(formData, setProgress);
      onUploadSuccess(data);
    } catch (error) {
      onUploadError(error.message || 'Upload failed');
    } finally {
      setProgress(null);
    }
  };
  
  const triggerFileInput = () => {
    fileInputRef.current.click();
  };
  
  return (
    <div className="video-uploader">
      {isLoading ? (
        <Loading message={progress
          ? `${progress.message}${progress.progress ? ` (${Math.round(progress.progress * 100)}%)` : ''}...`
          : 'Analyzing your voice and words...'} />
      ) : (
        <>
          <div 
            className={`upload-area ${isDragging ? 'dragging' : ''} ${file ? 'has-file' : ''}`}
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={triggerFileInput}
          >
            <input 
              type="file" 
              ref={fileInputRef}
              onChange={handleFileChange} 
              accept="video/*,audio/*"
              className="file-input"
            />
            
            <div className="upload-content">
              {file ? (
                <>
                  <div className="file-info">
                    <span className="file-name">{file.name}</span>
                    <span className="file-size">{(file.size / (1024 * 1024)).toFixed(2)} MB</span>
                  </div>
                </>
              ) : (
                <>
                  <div className="upload-icon">🎥</div>
                  <p className="upload-text">Drag and drop your video here or click to browse</p>
                  <p className="upload-hint">Video or audio: MP4, MOV, WebM, MP3, WAV, M4A (up to 15 minutes)</p>
                </>
              )}
            </div>
          </div>
          
          {caps && caps.keyless && !hasGeminiKey() && (
            <p className="upload-hint keyless-note">{KEYLESS_NOTE}</p>
          )}

          {file && (
            <button 
              className="btn-primary upload-button" 
              onClick={handleUpload}
            >
              Analyze Speech
            </button>
          )}
        </>
      )}
    </div>
  );
}

export default VideoUploader;
