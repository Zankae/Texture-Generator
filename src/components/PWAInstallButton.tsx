import React, { useEffect, useState } from 'react';
import { createPortal } from 'react-dom';
import { Download, Share, X } from 'lucide-react';
import { usePWAInstall } from '../hooks/usePWAInstall';

export const PWAInstallButton: React.FC = () => {
  const { isInstallable, isInstalled, isIOS, install } = usePWAInstall();
  const [showIOSGuide, setShowIOSGuide] = useState(false);

  useEffect(() => {
    if (!showIOSGuide) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setShowIOSGuide(false);
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [showIOSGuide]);

  if (isInstalled) {
    return null;
  }

  if (isInstallable) {
    return (
      <button
        type="button"
        onClick={install}
        className="inline-flex items-center gap-1 rounded-[7px] border border-[#66b858]/45 bg-[#66b858]/15 px-2 py-1 text-[11.5px] font-medium text-[#82d474] transition hover:bg-[#66b858]/25 active:translate-y-px whitespace-nowrap shrink-0 cursor-pointer sm:gap-1.5 sm:px-2.5 sm:py-1.5 sm:text-xs"
        title="Install Texture Generator"
      >
        <Download className="h-3.5 w-3.5" />
        <span className="hidden sm:inline">Install</span>
      </button>
    );
  }

  if (isIOS) {
    return (
      <>
        <button
          type="button"
          onClick={() => setShowIOSGuide(true)}
          className="inline-flex items-center gap-1 rounded-[7px] border border-[#66b858]/45 bg-[#66b858]/15 px-2 py-1 text-[11.5px] font-medium text-[#82d474] transition hover:bg-[#66b858]/25 whitespace-nowrap shrink-0 cursor-pointer sm:gap-1.5 sm:px-2.5 sm:py-1.5 sm:text-xs"
          title="Install on iPad / iPhone"
        >
          <Share className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">Install</span>
        </button>

        {showIOSGuide &&
          createPortal(
            <div
              className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs"
              onClick={() => setShowIOSGuide(false)}
            >
              <div
                className="w-full max-w-xs rounded-xl border border-[#2d3e34] bg-[#0d1110] p-4 shadow-2xl"
                onClick={(e) => e.stopPropagation()}
              >
                <div className="flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-[#e3ebe5]">
                    Install Texture Generator
                  </h3>
                  <button
                    type="button"
                    onClick={() => setShowIOSGuide(false)}
                    className="rounded-md p-1 text-[#8a9b90] hover:bg-[#19221e] hover:text-[#e3ebe5] cursor-pointer"
                    aria-label="Close"
                  >
                    <X className="h-4 w-4" />
                  </button>
                </div>
                <ol className="mt-3 space-y-1.5 text-xs leading-relaxed text-[#8a9b90]">
                  <li>
                    1. Tap <strong className="text-[#e3ebe5]">Share</strong> in Safari.
                  </li>
                  <li>
                    2. Tap <strong className="text-[#e3ebe5]">Add to Home Screen</strong>.
                  </li>
                </ol>
                <button
                  type="button"
                  onClick={() => setShowIOSGuide(false)}
                  className="mt-4 w-full rounded-lg border border-[#2d3e34] bg-[#19221e] py-2 text-xs font-medium text-[#e3ebe5] hover:bg-[#22302a] cursor-pointer"
                >
                  Done
                </button>
              </div>
            </div>,
            document.body
          )}
      </>
    );
  }

  return null;
};
