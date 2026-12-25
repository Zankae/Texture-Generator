import React from 'react';
import { createRoot } from 'react-dom/client';
import { registerSW } from 'virtual:pwa-register';
import App from './App.tsx';
import './index.css';

// Prevent browser/Safari pinch-zooming the app shell (image viewport handles its own zoom)
document.addEventListener('gesturestart', (e) => e.preventDefault());
document.addEventListener('gesturechange', (e) => e.preventDefault());
document.addEventListener('gestureend', (e) => e.preventDefault());
window.addEventListener(
  'wheel',
  (e) => {
    if (e.ctrlKey) {
      e.preventDefault();
    }
  },
  { passive: false }
);

if (import.meta.env.DEV) {
  // Purge any stale dev service worker / caches from prior sessions so dev preview never reloads into a blank frame
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker
      .getRegistrations()
      .then((regs) => {
        for (const reg of regs) {
          void reg.unregister();
        }
      })
      .catch(() => {
        // Ignore SW cleanup errors in restricted iframes
      });
  }
  if ('caches' in window) {
    caches
      .keys()
      .then((keys) => {
        for (const key of keys) {
          if (key.includes('workbox')) {
            void caches.delete(key);
          }
        }
      })
      .catch(() => {
        // Ignore cache cleanup errors
      });
  }
} else {
  // Production PWA: silent auto-update on reload / tab focus without showing any update prompt
  let hasReloadedForSW = false;
  if ('serviceWorker' in navigator) {
    navigator.serviceWorker.addEventListener('controllerchange', () => {
      if (hasReloadedForSW) return;
      hasReloadedForSW = true;
      window.location.reload();
    });
  }

  registerSW({
    immediate: true,
    onRegisteredSW(_swUrl, registration) {
      if (!registration) return;
      registration.update();
      document.addEventListener('visibilitychange', () => {
        if (document.visibilityState === 'visible') {
          registration.update();
        }
      });
    },
  });
}

interface ErrorBoundaryState {
  error: Error | null;
}

class AppErrorBoundary extends React.Component<
  { children: React.ReactNode },
  ErrorBoundaryState
> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  render() {
    if (this.state.error) {
      return (
        <div className="flex h-[100dvh] w-full flex-col items-center justify-center gap-3 bg-[#090c0b] p-6 text-center text-[#e3ebe5]">
          <div className="max-w-md rounded-xl border border-[#2d3e34] bg-[#0d1110] p-5 shadow-2xl">
            <h1 className="text-sm font-semibold text-[#f08a8a]">
              Something went wrong while rendering
            </h1>
            <p className="mt-2 break-words font-mono text-xs text-[#8a9b90]">
              {this.state.error.message || 'Unexpected runtime error'}
            </p>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="mt-4 inline-flex items-center justify-center rounded-[7px] border border-[#82d474] bg-[#66b858] px-3.5 py-1.5 text-xs font-semibold text-[#081207] transition hover:bg-[#82d474] cursor-pointer"
            >
              Reload App
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

createRoot(document.getElementById('root')!).render(
  <AppErrorBoundary>
    <App />
  </AppErrorBoundary>
);
