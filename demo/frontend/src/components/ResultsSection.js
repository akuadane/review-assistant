import React from 'react';
import OrientationScale from './OrientationScale';
import './ResultsSection.css';

function ResultsSection({ results }) {
  const hasResults = results !== null;
  
  const getOrientationDisplay = () => {
    if (!hasResults) return '—';
    const value = results.prediction.predicted_orientation;
    return value > 0 ? `+${value}` : value.toString();
  };

  const getConfidencePercent = () => {
    if (!hasResults) return 0;
    return Math.round(results.prediction.model_confidence * 100);
  };

  return (
    <section className={`results-section ${hasResults ? 'active' : ''}`}>
      <div className="section-header">
        <span className="section-number">02</span>
        <h2>Analysis Results</h2>
      </div>

      <div className="results-grid">
        {/* Prediction Card */}
        <div className="result-card prediction-card">
          <div className="card-header">
            <span className="card-icon">◇</span>
            <h3>Predicted Orientation</h3>
          </div>
          <div className="orientation-display">
            <div className="orientation-value">{getOrientationDisplay()}</div>
            <div className="orientation-label">
              {hasResults ? results.prediction.orientation_label : 'Waiting for analysis...'}
            </div>
          </div>
          <div className="confidence-bar-container">
            <label>Model Confidence</label>
            <div className="confidence-bar">
              <div 
                className="confidence-fill" 
                style={{ width: `${getConfidencePercent()}%` }}
              />
            </div>
            <span className="confidence-value">
              {hasResults ? `${getConfidencePercent()}%` : '—%'}
            </span>
          </div>
        </div>

        {/* Misalignment Card */}
        <div className="result-card misalignment-card">
          <div className="card-header">
            <span className="card-icon">◆</span>
            <h3>Alignment Analysis</h3>
          </div>
          
          <div className="status-indicators">
            <div className="status-item">
              <span className="status-label">Misalignment</span>
              <span className={`status-badge ${
                hasResults 
                  ? (results.misalignment.is_misaligned ? 'yes' : 'no') 
                  : ''
              }`}>
                {hasResults ? (results.misalignment.is_misaligned ? 'Yes' : 'No') : '—'}
              </span>
            </div>
            <div className="status-item">
              <span className="status-label">Needs Action</span>
              <span className={`status-badge ${
                hasResults 
                  ? (results.misalignment.needs_attention ? 'yes' : 'no') 
                  : ''
              }`}>
                {hasResults ? (results.misalignment.needs_attention ? 'Yes' : 'No') : '—'}
              </span>
            </div>
          </div>

          {hasResults && (
            <div className="alignment-details">
              <div className="alignment-detail-item">
                <span className="detail-label">Misalignment Score</span>
                <span className="detail-value">{results.misalignment.misalignment_score}</span>
              </div>
              <div className="alignment-detail-item">
                <span className="detail-label">Input Text Length</span>
                <span className="detail-value">{results.input.text_length} chars</span>
              </div>
              <div className="alignment-detail-item">
                <span className="detail-label">Alignment Difference</span>
                <span className="detail-value">{results.misalignment.alignment_diff}</span>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Reason Card - Full Width */}
      <div className="result-card reason-card">
        <div className="card-header">
          <span className="card-icon">◎</span>
          <h3>Reason for Analysis</h3>
        </div>
        <div className="reason-content">
          <p>
            {hasResults 
              ? results.misalignment.reason 
              : 'The analysis reason will appear here after you submit a review for evaluation.'}
          </p>
        </div>
      </div>

      <OrientationScale 
        orientation={hasResults ? results.prediction.predicted_orientation : null} 
      />
    </section>
  );
}

export default ResultsSection;

