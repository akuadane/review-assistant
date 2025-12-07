import React from 'react';
import './Header.css';

function Header() {
  return (
    <header className="header">
      <div className="logo">
        <span className="logo-icon">◈</span>
        <h1>Review Assistant</h1>
      </div>
      <p className="tagline">AI-Powered Paper Review Analysis</p>
    </header>
  );
}

export default Header;

