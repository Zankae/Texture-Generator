import React, { useState } from 'react';
import { Download, Share, X } from 'lucide-react';
import { usePWAInstall } from '../hooks/usePWAInstall';

export const PWAInstallButton: React.FC = () => {
  const { isInstallable, isInstalled, isIOS, install } = usePWAInstall();
  const [showIOSGuide, setShowIOSGuide] = useState(false);

  if (isInstalled) {
    return null;
  }

  if (isInstallable) {
    return (
      <button
        type="button"
        onClick={install}
        className="inline-flex items-center gap-1.5 rounded-lg border border-[#66b858]/50 bg-[#66b858]/15 px-2.5 py-1.5 text-xs font-medium text-[#82d474] transition hover:bg-[#66b858]/25 active:translate-y-px whitespace-nowrap shrink-0 cursor-pointer"
        title="Install Meadow Studio as an offline app"
      >
        <Download className="h-3.5 w-3.5" />
        <span>Install App</span>
      </button>
    );
  }

  if (isIOS) {
    return (
      <>
        <button
          type="button"
          onClick={() => setShowIOSGuide(true)}
          className="inline-flex items-center gap-1.5 rounded-lg border border-[#66b858]/45 bg-[#66b858]/15 px-2.5 py-1.5 text-xs font-medium text-[#82d474] transition hover:bg-[#66b858]/25 whitespace-nowrap shrink-0 cursor-pointer"
          title="Install on iPad / iPhone"
        >
          <Share className="h-3.5 w-3.5" />
          <span>Install</span>
        </button>

        {showIOSGuide && (
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs"
            onClick={() => setShowIOSGuide(false)}
          >
            <div
              className="w-full max-w-sm rounded-xl border border-[#2d3e34] bg-[#0d1110] p-5 shadow-2xl"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-[#e3ebe5]">
                  Install on iPad / iPhone
                </h3>
                <button
                  type="button"
                  onClick={() => setShowIOSGuide(false)}
                  className="rounded-md p-1 text-[#8a9b90] hover:bg-[#19221e] hover:text-[#e3ebe5] cursor-pointer"
                  aria-label="Close install instructions"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <ol className="mt-3 space-y-2 text-xs leading-relaxed text-[#8a9b90]">
                <li>
                  1. Tap the <strong className="text-[#e3ebe5]">Share</strong> icon in
                  Safari&apos;s toolbar.
                </li>
                <li>
                  2. Scroll down and tap{' '}
                  <strong className="text-[#e3ebe5]">Add to Home Screen</strong>.
                </li>
                <li>
                  3. Tap <strong className="text-[#82d474]">Add</strong> to launch Meadow
                  Studio fullscreen and offline.
                </li>
              </ol>
              <button
                type="button"
                onClick={() => setShowIOSGuide(false)}
                className="mt-4 w-full rounded-lg border border-[#2d3e34] bg-[#19221e] py-2 text-xs font-medium text-[#e3ebe5] hover:bg-[#22302a] cursor-pointer"
              >
                Got it
              </button>
            </div>
          </div>
        )}
      </>
    );
  }

  return null;
};
