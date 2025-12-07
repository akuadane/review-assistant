// ============================================
// Review Assistant - Frontend JavaScript
// ============================================

const API_BASE = 'http://localhost:5001/api';

// DOM Elements
const elements = {
    testSample: document.getElementById('testSample'),
    confidence: document.getElementById('confidence'),
    evaluation: document.getElementById('evaluation'),
    reviewText: document.getElementById('reviewText'),
    charCount: document.getElementById('charCount'),
    analyzeBtn: document.getElementById('analyzeBtn'),
    resultsSection: document.getElementById('resultsSection'),
    orientationValue: document.getElementById('orientationValue'),
    orientationLabel: document.getElementById('orientationLabel'),
    confidenceFill: document.getElementById('confidenceFill'),
    modelConfidence: document.getElementById('modelConfidence'),
    misalignedBadge: document.getElementById('misalignedBadge'),
    attentionBadge: document.getElementById('attentionBadge'),
    reasonText: document.getElementById('reasonText'),
    scaleMarker: document.getElementById('scaleMarker')
};

// ============================================
// Initialization
// ============================================

document.addEventListener('DOMContentLoaded', () => {
    loadTestSamples();
    setupEventListeners();
});

// ============================================
// Event Listeners
// ============================================

function setupEventListeners() {
    // Character count
    elements.reviewText.addEventListener('input', () => {
        elements.charCount.textContent = elements.reviewText.value.length;
    });
    
    // Test sample selection
    elements.testSample.addEventListener('change', async (e) => {
        if (e.target.value) {
            await loadSampleData(e.target.value);
        }
    });
    
    // Analyze button
    elements.analyzeBtn.addEventListener('click', analyzeReview);
    
    // Allow Enter key in textarea to NOT submit (for multiline input)
    elements.reviewText.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' && e.ctrlKey) {
            analyzeReview();
        }
    });
}

// ============================================
// API Functions
// ============================================

async function loadTestSamples() {
    try {
        const response = await fetch(`${API_BASE}/test-samples`);
        const samples = await response.json();
        
        samples.forEach(sample => {
            const option = document.createElement('option');
            option.value = sample.id;
            option.textContent = `Sample ${sample.id}: ${sample.preview}`;
            elements.testSample.appendChild(option);
        });
    } catch (error) {
        console.error('Failed to load test samples:', error);
        showNotification('Could not connect to server. Using offline mode.', 'warning');
    }
}

async function loadSampleData(sampleId) {
    try {
        const response = await fetch(`${API_BASE}/test-sample/${sampleId}`);
        const sample = await response.json();
        
        elements.reviewText.value = sample.text;
        elements.confidence.value = sample.confidence;
        elements.evaluation.value = sample.evaluation;
        elements.charCount.textContent = sample.text.length;
        
        // Add a subtle animation
        elements.reviewText.style.animation = 'none';
        elements.reviewText.offsetHeight; // Trigger reflow
        elements.reviewText.style.animation = 'fadeIn 0.3s ease';
    } catch (error) {
        console.error('Failed to load sample:', error);
    }
}

async function analyzeReview() {
    const text = elements.reviewText.value.trim();
    const confidence = parseInt(elements.confidence.value);
    const evaluation = parseInt(elements.evaluation.value);
    
    if (!text) {
        showNotification('Please enter review text or select a sample.', 'warning');
        elements.reviewText.focus();
        return;
    }
    
    // Set loading state
    elements.analyzeBtn.classList.add('loading');
    elements.analyzeBtn.disabled = true;
    
    try {
        const response = await fetch(`${API_BASE}/analyze`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ text, confidence, evaluation })
        });
        
        const result = await response.json();
        
        if (response.ok) {
            displayResults(result);
        } else {
            showNotification(result.error || 'Analysis failed', 'error');
        }
    } catch (error) {
        console.error('Analysis failed:', error);
        showNotification('Could not connect to server. Please try again.', 'error');
    } finally {
        elements.analyzeBtn.classList.remove('loading');
        elements.analyzeBtn.disabled = false;
    }
}

// ============================================
// Display Functions
// ============================================

function displayResults(result) {
    const { prediction, misalignment } = result;
    
    // Activate results section
    elements.resultsSection.classList.add('active');
    
    // Update orientation display
    const orientationSign = prediction.predicted_orientation > 0 ? '+' : '';
    elements.orientationValue.textContent = `${orientationSign}${prediction.predicted_orientation}`;
    elements.orientationLabel.textContent = prediction.orientation_label;
    
    // Update confidence bar
    const confidencePercent = Math.round(prediction.model_confidence * 100);
    elements.confidenceFill.style.width = `${confidencePercent}%`;
    elements.modelConfidence.textContent = `${confidencePercent}%`;
    
    // Update misalignment badges
    updateBadge(elements.misalignedBadge, misalignment.is_misaligned);
    updateBadge(elements.attentionBadge, misalignment.needs_attention);
    
    // Update reason text
    elements.reasonText.textContent = misalignment.reason;
    
    // Update scale marker
    updateScaleMarker(prediction.predicted_orientation);
    
    // Scroll to results
    elements.resultsSection.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

function updateBadge(element, isActive) {
    element.textContent = isActive ? 'Yes' : 'No';
    element.className = `status-badge ${isActive ? 'yes' : 'no'}`;
}

function updateScaleMarker(orientation) {
    // Calculate position (orientation ranges from -2 to 2)
    // Map to percentage: -2 -> 10%, -1 -> 30%, 0 -> 50%, 1 -> 70%, 2 -> 90%
    const percent = ((orientation + 2) / 4) * 80 + 10;
    elements.scaleMarker.style.left = `${percent}%`;
    elements.scaleMarker.classList.add('visible');
}

// ============================================
// Notification System
// ============================================

function showNotification(message, type = 'info') {
    // Remove existing notifications
    const existing = document.querySelector('.notification');
    if (existing) existing.remove();
    
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.innerHTML = `
        <span class="notification-icon">${getNotificationIcon(type)}</span>
        <span class="notification-message">${message}</span>
    `;
    
    // Add styles dynamically
    notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 12px 20px;
        background: ${type === 'error' ? 'var(--danger-bg)' : type === 'warning' ? 'var(--warning-bg)' : 'var(--info-bg)'};
        color: ${type === 'error' ? 'var(--danger)' : type === 'warning' ? 'var(--warning)' : 'var(--info)'};
        border: 1px solid currentColor;
        border-radius: var(--radius-md);
        font-size: 0.9375rem;
        font-weight: 500;
        z-index: 1000;
        animation: slideIn 0.3s ease;
        box-shadow: var(--shadow-md);
    `;
    
    document.body.appendChild(notification);
    
    // Auto-remove after 4 seconds
    setTimeout(() => {
        notification.style.animation = 'fadeOut 0.3s ease forwards';
        setTimeout(() => notification.remove(), 300);
    }, 4000);
}

function getNotificationIcon(type) {
    switch (type) {
        case 'error': return '✕';
        case 'warning': return '⚠';
        case 'success': return '✓';
        default: return 'ℹ';
    }
}

// Add animation keyframes dynamically
const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from { transform: translateX(100%); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
    @keyframes fadeOut {
        from { opacity: 1; }
        to { opacity: 0; transform: translateY(-10px); }
    }
`;
document.head.appendChild(style);

