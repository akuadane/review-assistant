import React from 'react';
import './InputSection.css';

function InputSection({ 
  testSamples, 
  formData, 
  onFormChange, 
  onSampleSelect, 
  onAnalyze, 
  loading 
}) {
  return (
    <section className="input-section">
      <div className="section-header">
        <span className="section-number">01</span>
        <h2>Input</h2>
        <div className="model-selector">
          <label htmlFor="modelSelect">Model</label>
          <div className="select-wrapper model-select-wrapper">
            <select
              id="modelSelect"
              value={formData.model}
              onChange={(e) => onFormChange('model', e.target.value)}
            >
              <option value="tfidf_lr">TF-IDF LR</option>
              <option value="xlmr">XLM-R</option>
            </select>
            <span className="select-arrow">▾</span>
          </div>
        </div>
      </div>

      <div className="input-grid">
        {/* Test Sample Selector */}
        <div className="form-group test-selector">
          <label htmlFor="testSample">Load Test Sample</label>
          <div className="select-wrapper">
            <select
              id="testSample"
              onChange={(e) => onSampleSelect(e.target.value)}
              defaultValue=""
            >
              <option value="">— Select a sample review —</option>
              {testSamples.map((sample) => (
                <option key={sample.id} value={sample.id}>
                  Sample {sample.id}: {sample.preview}
                </option>
              ))}
            </select>
            <span className="select-arrow">▾</span>
          </div>
        </div>

        {/* Confidence Selector */}
        <div className="form-group">
          <label htmlFor="confidence">Confidence</label>
          <div className="select-wrapper">
            <select
              id="confidence"
              value={formData.confidence}
              onChange={(e) => onFormChange('confidence', parseInt(e.target.value))}
            >
              <option value={1}>1 - Very Low</option>
              <option value={2}>2 - Low</option>
              <option value={3}>3 - Medium</option>
              <option value={4}>4 - High</option>
              <option value={5}>5 - Very High</option>
            </select>
            <span className="select-arrow">▾</span>
          </div>
        </div>

        {/* Evaluation Selector */}
        <div className="form-group">
          <label htmlFor="evaluation">Evaluation</label>
          <div className="select-wrapper">
            <select
              id="evaluation"
              value={formData.evaluation}
              onChange={(e) => onFormChange('evaluation', parseInt(e.target.value))}
            >
              <option value={-2}>-2 Strong Reject</option>
              <option value={-1}>-1 Reject</option>
              <option value={0}>0 Neutral</option>
              <option value={1}>+1 Accept</option>
              <option value={2}>+2 Strong Accept</option>
            </select>
            <span className="select-arrow">▾</span>
          </div>
        </div>
      </div>

      {/* Review Display Area - Shows loaded sample */}
      <div className="form-group review-display">
        <label htmlFor="reviewDisplay">Review</label>
        <div className="review-box" id="reviewDisplay">
          {formData.text || 'Select a test sample above to load a review...'}
        </div>
      </div>

      {/* Editor Text Area - For custom input */}
      <div className="form-group editor-input">
        <label htmlFor="editorText">Text</label>
        <textarea
          id="editorText"
          placeholder="Enter or edit text here for analysis..."
          rows={4}
          value={formData.editorText || ''}
          onChange={(e) => onFormChange('editorText', e.target.value)}
        />
        <span className="char-count">
          <span>{(formData.editorText || '').length}</span> characters
        </span>
      </div>

      {/* Analyze Button */}
      <button
        className={`btn-analyze ${loading ? 'loading' : ''}`}
        onClick={onAnalyze}
        disabled={loading}
      >
        <span className="btn-text">Analyze Review</span>
        <span className="btn-icon">→</span>
        <div className="btn-loader" />
      </button>
    </section>
  );
}

export default InputSection;

