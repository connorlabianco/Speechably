import React from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useAuth } from '../../contexts/AuthContext';
import ApiKeySettings from '../ApiKeySettings';
import '../../styles/components/layout/Header.css';

function Header() {
  const { user, logout, isAuthenticated } = useAuth();
  const navigate = useNavigate();

  const handleLogout = async () => {
    try {
      await logout();
      navigate('/login');
    } catch (error) {
      console.error('Logout error:', error);
    }
  };

  return (
    <header className="header">
      <div className="header-container">
        <Link to="/" className="logo">
          <img src="/logo-cat.png" alt="Speechablys Logo" className="logo-icon" />
          <span className="logo-text">Speechablys</span>
        </Link>
        <nav className="main-nav">
          <ul className="nav-links">
            <li><Link to="/" className="nav-link">Home</Link></li>
            {isAuthenticated && (
              <>
                <li><Link to="/dashboard" className="nav-link">Dashboard</Link></li>
                <li><Link to="/history" className="nav-link">History</Link></li>
              </>
            )}
          </ul>
          <ApiKeySettings />
          {isAuthenticated ? (
            <div className="user-menu">
              {user && (
                <div className="user-info">
                  {user.picture && (
                    <img 
                      src={user.picture} 
                      alt={user.name || 'User'} 
                      className="user-avatar"
                    />
                  )}
                  <span className="user-name">{user.name || user.email || 'Guest'}</span>
                </div>
              )}
              <button 
                className="btn-logout"
                onClick={handleLogout}
                type="button"
              >
                Logout
              </button>
            </div>
          ) : (
            <Link to="/login" className="btn-login">Login</Link>
          )}
        </nav>
      </div>
    </header>
  );
}

export default Header;
