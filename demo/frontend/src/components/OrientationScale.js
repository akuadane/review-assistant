import React from 'react';
import './OrientationScale.css';

function OrientationScale({ orientation }) {
  // Calculate marker position
  // orientation ranges from -2 to 2
  // Map to percentage: -2 -> 10%, -1 -> 30%, 0 -> 50%, 1 -> 70%, 2 -> 90%
  const getMarkerPosition = () => {
    if (orientation === null) return 50;
    return ((orientation + 2) / 4) * 80 + 10;
  };

  return (
    <div className="orientation-scale">
      <div className="scale-labels">
        <span>Strongly Negative</span>
        <span>Negative</span>
        <span>Neutral</span>
        <span>Positive</span>
        <span>Strongly Positive</span>
      </div>
      <div className="scale-bar">
        <div className="scale-segment neg-2" />
        <div className="scale-segment neg-1" />
        <div className="scale-segment neutral" />
        <div className="scale-segment pos-1" />
        <div className="scale-segment pos-2" />
        <div 
          className={`scale-marker ${orientation !== null ? 'visible' : ''}`}
          style={{ left: `${getMarkerPosition()}%` }}
        />
      </div>
      <div className="scale-values">
        <span>-2</span>
        <span>-1</span>
        <span>0</span>
        <span>+1</span>
        <span>+2</span>
      </div>
    </div>
  );
}

export default OrientationScale;

