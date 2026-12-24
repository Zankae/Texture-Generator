import React, { useState } from 'react';
import { ChevronRight, RotateCcw, X } from 'lucide-react';
import {
  DEFAULT_PARAMS,
  PRESETS,
  SLIDER_SECTIONS,
  type GrassParams,
  type ParamKey,
  type StylePreset,
  type TextureResolution,
} from '../engine/schema';

interface StudioSidebarProps {
  open: boolean;
  onClose: () => void;
  params: GrassParams;
  activePreset: string | null;
  autoRender: boolean;
  resolution: TextureResolution;
  onToggleAutoRender: (checked: boolean) => void;
  onSelectPreset: (preset: StylePreset) => void;
  onChangeParam: (key: ParamKey, value: number) => void;
  onResetParam: (key: ParamKey) => void;
  onResetAll: () => void;
}

export const StudioSidebar: React.FC<StudioSidebarProps> = ({
  open,
  onClose,
  params,
  activePreset,
  autoRender,
  resolution,
  onToggleAutoRender,
  onSelectPreset,
  onChangeParam,
  onResetParam,
  onResetAll,
}) => {
  const [openSections, setOpenSections] = useState<Record<string, boolean>>(() =>
    SLIDER_SECTIONS.reduce<Record<string, boolean>>((acc, s) => {
      acc[s.id] = s.defaultOpen;
      return acc;
    }, {})
  );

  const toggleSection = (id: string) => {
    setOpenSections((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const showHiResNotice = resolution >= 3072 && !autoRender;

  return (
    <>
      {/* Backdrop scrim on tablet / phone */}
      {open && (
        <div
          className="fixed inset-0 z-30 bg-black/60 backdrop-blur-[1px] lg:hidden"
          onClick={onClose}
          aria-hidden="true"
        />
      )}

      <aside
        className={[
          'fixed inset-y-0 left-0 z-40 flex w-[min(88vw,356px)] shrink-0 flex-col border-r border-[#1f2b24] bg-[#0d1110] shadow-2xl transition-transform duration-200 ease-out',
          'lg:static lg:z-10 lg:w-[344px] lg:shadow-none lg:transition-[margin] lg:duration-200',
          open
            ? 'translate-x-0 lg:ml-0'
            : '-translate-x-full lg:ml-[-344px] lg:translate-x-0',
        ].join(' ')}
        style={{
          paddingTop: 'env(safe-area-inset-top)',
          paddingBottom: 'env(safe-area-inset-bottom)',
        }}
        aria-label="Meadow Studio Parameters"
      >
        {/* Sidebar Header: Presets + Auto-Render */}
        <div className="flex shrink-0 flex-col gap-2.5 border-b border-[#1f2b24] px-3 py-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#8a9b90]">
              Style Presets
            </span>
            <div className="flex items-center gap-3">
              <label
                className="inline-flex cursor-pointer select-none items-center gap-1.5 text-[11.5px] text-[#8a9b90]"
                title="Automatically re-render when adjusting sliders"
              >
                <input
                  type="checkbox"
                  checked={autoRender}
                  onChange={(e) => onToggleAutoRender(e.target.checked)}
                  className="h-3.5 w-3.5 cursor-pointer accent-[#66b858]"
                />
                <span>Auto-Render</span>
              </label>
              <button
                type="button"
                onClick={onClose}
                className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-[#1f2b24] bg-[#131917] text-[#8a9b90] hover:border-[#2d3e34] hover:text-[#e3ebe5] lg:hidden cursor-pointer"
                aria-label="Close Controls"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>

          {showHiResNotice && (
            <div className="rounded-md border border-[#d4a64a]/30 bg-[#d4a64a]/10 px-2.5 py-1.5 text-[11px] text-[#d4a64a]">
              Auto-Render paused for 3K/4K — tap Render when ready.
            </div>
          )}

          <div className="grid grid-cols-3 gap-1.5">
            {PRESETS.map((preset) => {
              const isActive = activePreset === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => onSelectPreset(preset)}
                  className={[
                    'truncate rounded-md border px-2 py-1.5 text-center text-[11px] font-medium transition cursor-pointer',
                    isActive
                      ? 'border-[#66b858]/45 bg-[#66b858]/15 text-[#82d474]'
                      : 'border-[#1f2b24] bg-[#131917] text-[#8a9b90] hover:border-[#2d3e34] hover:bg-[#19221e] hover:text-[#e3ebe5]',
                  ].join(' ')}
                >
                  {preset.name}
                </button>
              );
            })}
          </div>
        </div>

        {/* Scrollable Accordion Controls */}
        <div className="studio-scroll flex-1 overflow-y-auto px-2.5 pt-2 pb-6">
          {SLIDER_SECTIONS.map((sec) => {
            const isOpen = !!openSections[sec.id];
            return (
              <div
                key={sec.id}
                className="mb-2 overflow-hidden rounded-lg border border-[#1f2b24] bg-[#131917]"
              >
                <button
                  type="button"
                  onClick={() => toggleSection(sec.id)}
                  className="flex w-full items-center justify-between px-2.5 py-2.5 text-left text-xs font-semibold text-[#e3ebe5] transition hover:bg-white/[0.03] cursor-pointer"
                >
                  <span>{sec.title}</span>
                  <ChevronRight
                    className={[
                      'h-3.5 w-3.5 text-[#8a9b90] transition-transform duration-150',
                      isOpen ? 'rotate-90' : '',
                    ].join(' ')}
                  />
                </button>

                {isOpen && (
                  <div className="border-t border-[#1f2b24] px-2.5 pt-1 pb-3">
                    {sec.sliders.map((s) => {
                      const val = params[s.key];
                      const isModified = Math.abs(val - DEFAULT_PARAMS[s.key]) > 0.0001;
                      return (
                        <div key={s.key} className="mt-2.5">
                          <div className="mb-1 flex items-center justify-between gap-2">
                            <span
                              onDoubleClick={() => onResetParam(s.key)}
                              title="Double-click to reset to default"
                              className="cursor-pointer select-none text-[11.5px] text-[#8a9b90] transition hover:text-[#e3ebe5]"
                            >
                              {s.label}
                            </span>
                            <div className="flex items-center gap-1.5">
                              {isModified && (
                                <button
                                  type="button"
                                  onClick={() => onResetParam(s.key)}
                                  title={`Reset ${s.label} to ${s.fmt(s.def)}`}
                                  className="rounded p-0.5 text-[#5d6e63] hover:bg-[#19221e] hover:text-[#82d474] cursor-pointer"
                                  aria-label={`Reset ${s.label}`}
                                >
                                  <RotateCcw className="h-2.5 w-2.5" />
                                </button>
                              )}
                              <span className="min-w-[44px] text-right font-mono text-[11px] tabular-nums text-[#82d474]">
                                {s.fmt(val)}
                              </span>
                            </div>
                          </div>
                          <input
                            type="range"
                            className="studio-range"
                            min={s.min}
                            max={s.max}
                            step={s.step}
                            value={val}
                            onChange={(e) => onChangeParam(s.key, parseFloat(e.target.value))}
                          />
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            );
          })}

          <button
            type="button"
            onClick={onResetAll}
            className="mt-1 flex w-full items-center justify-center gap-1.5 rounded-lg border border-[#1f2b24] bg-[#131917] py-2 text-xs font-medium text-[#8a9b90] transition hover:border-[#2d3e34] hover:bg-[#19221e] hover:text-[#e3ebe5] cursor-pointer"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            <span>Reset All Parameters</span>
          </button>
        </div>
      </aside>
    </>
  );
};
