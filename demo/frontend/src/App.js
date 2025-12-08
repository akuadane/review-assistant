import React, { useState, useEffect, useCallback } from 'react';
import Header from './components/Header';
import InputSection from './components/InputSection';
import ResultsSection from './components/ResultsSection';
import Notification from './components/Notification';
import './App.css';

const API_BASE = 'http://localhost:5001/api';

function App() {
  const [testSamples, setTestSamples] = useState([]);
  const [formData, setFormData] = useState({
    text: '',
    translation: '',
    confidence: 3,
    evaluation: 0,
    model: 'xlmr'
  });
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(false);
  const [notification, setNotification] = useState(null);

  // Load test samples on mount
  useEffect(() => {
    loadTestSamples();
  }, []);

  const loadTestSamples = async () => {
    try {
      const response = await fetch(`${API_BASE}/test-samples`);
      const samples = await response.json();
      setTestSamples(samples);
    } catch (error) {
      console.error('Failed to load test samples:', error);
      showNotification('Could not connect to server. Make sure backend is running.', 'warning');
    }
  };

  const loadSampleData = async (sampleId) => {
    if (!sampleId) return;
    
    try {
      const response = await fetch(`${API_BASE}/test-sample/${sampleId}`);
      const sample = await response.json();
      setFormData(prev => ({
        ...prev,
        text: sample.text,
        confidence: sample.confidence,
        evaluation: sample.evaluation,
        translation: sample.translation
      }));
    } catch (error) {
      console.error('Failed to load sample:', error);
    }
  };

  const analyzeReview = async () => {
    // Use editor text if provided, otherwise use loaded sample text
    const textToAnalyze = formData.text.trim();
    
    if (!textToAnalyze) {
      showNotification('Please enter text in the editor or select a sample.', 'warning');
      return;
    }

    setLoading(true);

    try {
      const response = await fetch(`${API_BASE}/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text: textToAnalyze,
          confidence: formData.confidence,
          evaluation: formData.evaluation,
          model: formData.model
        })
      });

      const result = await response.json();

      if (response.ok) {
        setResults(result);
      } else {
        showNotification(result.error || 'Analysis failed', 'error');
      }
    } catch (error) {
      console.error('Analysis failed:', error);
      showNotification('Could not connect to server. Please try again.', 'error');
    } finally {
      setLoading(false);
    }
  };

  const showNotification = useCallback((message, type = 'info') => {
    setNotification({ message, type });
    setTimeout(() => setNotification(null), 4000);
  }, []);

  const handleFormChange = (field, value) => {
    setFormData(prev => ({ ...prev, [field]: value }));
  };

  return (
    <div className="app-container">
      {/* Decorative backgrounds */}
      <div className="bg-gradient" />
      <div className="bg-pattern" />

      <Header />

      <main className="main-content">
        <InputSection
          testSamples={testSamples}
          formData={formData}
          onFormChange={handleFormChange}
          onSampleSelect={loadSampleData}
          onAnalyze={analyzeReview}
          loading={loading}
        />

        <div className="section-divider">
          <span className="divider-dot" />
          <span className="divider-dot" />
          <span className="divider-dot" />
        </div>

        <ResultsSection results={results} />
      </main>

      <footer className="footer">
        <p>Review Assistant Demo • Built for academic paper review analysis</p>
      </footer>

      {notification && (
        <Notification
          message={notification.message}
          type={notification.type}
          onClose={() => setNotification(null)}
        />
      )}
    </div>
  );
}

export default App;

