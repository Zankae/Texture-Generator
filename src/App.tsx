import React, { useState } from 'react';
import { Sprout } from 'lucide-react';
import { OfflineIndicator } from './components/OfflineIndicator';
import { PWAInstallButton } from './components/PWAInstallButton';
import {
  GrassGeneratorTab,
  renderGrassToolbarControls,
} from './tabs/GrassGeneratorTab';
import { TEXTURE_TABS, type TextureTabId } from './tabs/registry';
import { APP_VERSION } from './version';

function TabIcon({ id, className }: { id: TextureTabId; className?: string }) {
  switch (id) {
    case 'grass':
    default:
      return <Sprout className={className} />;
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TextureTabId>('grass');

  return (
    <div
      className="flex h-[100dvh] w-full flex-col overflow-hidden bg-[#090c0b] text-[#e3ebe5]"
      style={{ paddingTop: 'env(safe-area-inset-top)' }}
    >
      {activeTab === 'grass' && (
        <GrassGeneratorTab
          renderToolbar={(toolbar) => {
            const controls = renderGrassToolbarControls(toolbar);
            return (
              <header className="z-20 shrink-0 border-b border-[#1f2b24] bg-[#0d1110]">
                <div className="flex items-center justify-between gap-2 px-3 py-2">
                  {/* Left: Brand + Version + Desktop Top Tabs */}
                  <div className="flex min-w-0 items-center gap-2.5">
                    {controls.mobileLeftButton}

                    <div className="flex items-center gap-2 whitespace-nowrap">
                      <img
                        src={`${import.meta.env.BASE_URL}icon.svg`}
                        alt=""
                        className="h-5 w-5 shrink-0 rounded-[4px]"
                      />
                      <span className="text-sm font-semibold tracking-[0.01em] text-[#e3ebe5]">
                        Texture Generator
                      </span>
                      <span className="rounded bg-[#19221e] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[#8a9b90]">
                        {APP_VERSION}
                      </span>
                    </div>

                    {/* Desktop Top Tabs */}
                    <nav
                      aria-label="Texture Types"
                      className="ml-2 hidden items-center gap-1 rounded-[7px] border border-[#1f2b24] bg-[#131917] p-0.5 lg:inline-flex"
                    >
                      {TEXTURE_TABS.map((tab) => {
                        const isActive = activeTab === tab.id;
                        return (
                          <button
                            key={tab.id}
                            type="button"
                            onClick={() => setActiveTab(tab.id)}
                            className={[
                              'inline-flex items-center gap-1.5 rounded-[5px] px-2.5 py-1 text-xs font-medium transition cursor-pointer',
                              isActive
                                ? 'bg-[#66b858]/18 text-[#82d474]'
                                : 'text-[#8a9b90] hover:bg-white/[0.04] hover:text-[#e3ebe5]',
                            ].join(' ')}
                          >
                            <TabIcon id={tab.id} className="h-3.5 w-3.5" />
                            <span>{tab.label}</span>
                          </button>
                        );
                      })}
                    </nav>
                  </div>

                  {/* Right: Active Tab Controls + Generate + Export + Install */}
                  <div className="flex items-center gap-1.5">
                    {controls.desktopMiddle}
                    {controls.primaryActions}
                    <PWAInstallButton />
                  </div>
                </div>

                {/* Tablet & Phone Compact Action Strip */}
                {controls.mobileSubStrip}
              </header>
            );
          }}
        />
      )}

      {/* iPad & Phone Bottom Tab Bar */}
      <nav
        aria-label="Texture Types"
        className="z-20 flex shrink-0 items-center justify-around border-t border-[#1f2b24] bg-[#0d1110] px-2 pt-1.5 lg:hidden"
        style={{ paddingBottom: 'max(0.45rem, env(safe-area-inset-bottom))' }}
      >
        {TEXTURE_TABS.map((tab) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setActiveTab(tab.id)}
              className={[
                'flex min-w-[76px] flex-col items-center justify-center gap-0.5 rounded-lg px-3 py-1 text-[11px] font-medium transition cursor-pointer',
                isActive ? 'text-[#82d474]' : 'text-[#8a9b90]',
              ].join(' ')}
            >
              <TabIcon id={tab.id} className="h-4 w-4" />
              <span>{tab.label}</span>
            </button>
          );
        })}
      </nav>

      <OfflineIndicator />
    </div>
  );
}
