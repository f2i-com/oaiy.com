import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import SignedIn from './SignIn';
import { SERVER_PAGE } from './serverPage';
import { ToastProvider } from './Toasts';
import { applyTheme, initialTheme } from './theme';
import './styles.css';
import './workspace.css';
import './setup.css';
import './calendar.css';
import './sidebar.css';
import './contacts.css';
import './messages.css';

// Set the theme class before first paint to avoid a flash of the wrong theme.
applyTheme(initialTheme());

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <ToastProvider>
      {SERVER_PAGE ? <SignedIn><App /></SignedIn> : <App />}
    </ToastProvider>
  </React.StrictMode>,
);
