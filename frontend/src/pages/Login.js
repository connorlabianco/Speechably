import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { useAuth } from '../contexts/AuthContext';
import { getAuthConfig } from '../services/api';
import Loading from '../components/layout/Loading';
import '../styles/pages/Login.css';

function Login() {
  const { login, loginAsGuest, isAuthenticated, loading, checkAuth } = useAuth();
  const navigate = useNavigate();
  const [errorMessage, setErrorMessage] = useState('');
  const [authConfig, setAuthConfig] = useState({ mode: 'guest', google_enabled: false });
  const [guestBusy, setGuestBusy] = useState(false);

  useEffect(() => {
    getAuthConfig().then(setAuthConfig);
  }, []);

  // Check if we're coming from OAuth callback
  useEffect(() => {
    const urlParams = new URLSearchParams(window.location.search);
    const success = urlParams.get('success');
    const error = urlParams.get('error');
    
    if (error) {
      setErrorMessage('Authentication failed. Please try again.');
      // Remove error from URL
      window.history.replaceState({}, document.title, '/login');
      return;
    }
    
    if (success === 'true') {
      // We're coming back from successful OAuth
      // Remove the success parameter from URL
      window.history.replaceState({}, document.title, '/login');
      // Check auth status and redirect
      handleOAuthCallback();
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Redirect if already authenticated
  useEffect(() => {
    if (!loading && isAuthenticated) {
      navigate('/dashboard', { replace: true });
    }
  }, [isAuthenticated, loading, navigate]);

  const handleOAuthCallback = async () => {
    try {
      // Check auth status after OAuth callback
      // The backend should have set the session cookie
      await checkAuth();
      // If successful, the useEffect above will redirect
    } catch (error) {
      console.error('OAuth callback error:', error);
    }
  };

  const handleLogin = () => {
    login();
  };

  const handleGuest = async () => {
    setGuestBusy(true);
    setErrorMessage('');
    try {
      await loginAsGuest();
    } catch (e) {
      setErrorMessage(e.message || 'Could not start a guest session.');
    } finally {
      setGuestBusy(false);
    }
  };

  const guestEnabled = authConfig.mode === 'guest' || authConfig.mode === 'both';

  if (loading) {
    return <Loading />;
  }

  if (isAuthenticated) {
    return null; // Will redirect via useEffect
  }

  return (
    <div className="login-page">
      {/* Base44 gradient background elements */}
      <div className="gradient-bg"></div>
      <div className="gradient-overlay"></div>
      <div className="orb orb1"></div>
      <div className="orb orb2"></div>
      <div className="orb orb3"></div>
      <div className="orb orb4"></div>
      <div className="grain"></div>

      <div className="login-container">
        <div className="login-card">
          <div className="login-header">
            <img src="/logo-cat.png" alt="Speechablys Logo" className="logo-icon" />
            <h1>Speechablys</h1>
            <p className="login-subtitle">Sign in to get started</p>
          </div>
          
          <div className="login-content">
            <p className="login-description">
              Create confidence through user-driven feedback. Analyze your speech patterns and get personalized coaching.
            </p>
            
            {errorMessage && (
              <div className="login-error">
                {errorMessage}
              </div>
            )}
            
            {guestEnabled && (
              <button className="btn-google-login" onClick={handleGuest} type="button" disabled={guestBusy}
                      style={{ marginBottom: authConfig.google_enabled ? '0.75rem' : 0 }}>
                <span>{guestBusy ? 'Starting...' : 'Continue without an account'}</span>
              </button>
            )}

            {authConfig.google_enabled && (
            <button 
              className="btn-google-login"
              onClick={handleLogin}
              type="button"
            >
              <svg className="google-icon" viewBox="0 0 24 24">
                <path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"/>
                <path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"/>
                <path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"/>
                <path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"/>
              </svg>
              <span>Continue with Google</span>
            </button>
            )}
            
            <p className="login-footer">
              Guest sessions live in this browser only. You will need your own free Gemini API key (🔑 at the top).
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

export default Login;
