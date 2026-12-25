import React, { useState } from 'react';
import { ChevronDown, ChevronRight, RotateCcw } from 'lucide-react';
import {
  DEFAULT_PARAMS,
  SLIDER_SECTIONS,
  type DetailLevel,
  type GrassParams,
  type ParamKey,
} from '../engine/schema';
import { getTimeOfDayPhase } from '../engine/timeOfDay';
import type { UserPreset } from '../presets/presetStore';
import { PresetDropdown } from './PresetDropdown';

interface StudioSidebarProps {
  open: boolean;
  onClose: () => void;
  detailLevel: DetailLevel;
  params: GrassParams;
  presets: UserPreset<GrassParams>[];
  activePresetId: string | null;
  liveUpdate: boolean;
  onToggleLiveUpdate: (checked: boolean) => void;
  onSelectPreset: (preset: UserPreset<GrassParams>) => void;
  onToggleFavoritePreset: (id: string) => void;
  onDeletePreset: (id: string) => void;
  onRequestThumbnail: () => string;
  onSavePreset: (name: string, favorite: boolean, thumbnail: string) => void;
  onChangeParam: (key: ParamKey, value: number) => void;
  onResetParam: (key: ParamKey) => void;
  onResetAll: () => void;
}

export const StudioSidebar: React.FC<StudioSidebarProps> = ({
  open,
  onClose,
  detailLevel,
  params,
  presets,
  activePresetId,
  liveUpdate,
  onToggleLiveUpdate,
  onSelectPreset,
  onToggleFavoritePreset,
  onDeletePreset,
  onRequestThumbnail,
  onSavePreset,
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

  if (!open) return null;

  const visibleSections = SLIDER_SECTIONS.filter(
    (sec) => !sec.lods || sec.lods.includes(detailLevel)
  );

  return (
    <aside
      className={[
        'z-20 flex shrink-0 flex-col bg-[#0d1110]',
        'h-[52%] w-full border-t border-[#1f2b24]',
        'md:h-full md:w-[296px] md:border-t-0 md:border-r lg:w-[328px]',
      ].join(' ')}
      aria-label="Grass Parameters"
    >
      {/* Compact Header: Preset Dropdown + Live Update + Reset */}
      <div className="flex shrink-0 flex-col gap-2 border-b border-[#1f2b24] px-3 py-2">
        <PresetDropdown
          presets={presets}
          activePresetId={activePresetId}
          onSelectPreset={onSelectPreset}
          onToggleFavorite={onToggleFavoritePreset}
          onDeletePreset={onDeletePreset}
          onRequestThumbnail={onRequestThumbnail}
          onSavePreset={onSavePreset}
        />

        <div className="flex items-center justify-between gap-2">
          <label className="inline-flex cursor-pointer select-none items-center gap-2 text-xs font-medium text-[#c5d4c9]">
            <input
              type="checkbox"
              checked={liveUpdate}
              onChange={(e) => onToggleLiveUpdate(e.target.checked)}
              className="h-3.5 w-3.5 cursor-pointer accent-[#66b858]"
            />
            <span>Live Update</span>
          </label>

          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={onResetAll}
              className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-[#1f2b24] bg-[#131917] text-[#8a9b90] hover:border-[#2d3e34] hover:text-[#e3ebe5] cursor-pointer"
              title="Reset defaults"
              aria-label="Reset defaults"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={onClose}
              className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-[#1f2b24] bg-[#131917] text-[#8a9b90] hover:border-[#2d3e34] hover:text-[#e3ebe5] md:hidden cursor-pointer"
              title="Hide controls"
              aria-label="Hide controls"
            >
              <ChevronDown className="h-4 w-4" />
            </button>
          </div>
        </div>
      </div>

      {/* Collapsible Parameter Sections */}
      <div className="studio-scroll flex-1 overflow-y-auto px-2.5 pt-2 pb-4">
        {visibleSections.map((sec) => {
          const isOpen = !!openSections[sec.id];
          const visibleSliders = sec.sliders.filter(
            (s) => !s.lods || s.lods.includes(detailLevel)
          );
          if (visibleSliders.length === 0) return null;

          return (
            <div
              key={sec.id}
              className="mb-2 overflow-hidden rounded-lg border border-[#1f2b24] bg-[#131917]"
            >
              <button
                type="button"
                onClick={() => toggleSection(sec.id)}
                className="flex w-full items-center justify-between px-2.5 py-2 text-left text-xs font-semibold text-[#e3ebe5] transition hover:bg-white/[0.03] cursor-pointer"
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
                <div className="touch-slider-gutter border-t border-[#1f2b24] pl-6 pr-2.5 pt-1 pb-3 lg:px-2.5">
                  {visibleSliders.map((s) => {
                    const val = params[s.key];
                    const isModified = Math.abs(val - DEFAULT_PARAMS[s.key]) > 0.0001;
                    const isTimeOfDay = s.key === 'timeOfDay';
                    return (
                      <div key={s.key} className="mt-2.5">
                        <div className="mb-1 flex items-center justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-1.5">
                            <span
                              onDoubleClick={() => onResetParam(s.key)}
                              className="cursor-pointer select-none text-[11.5px] text-[#98a89d] transition hover:text-[#e3ebe5]"
                            >
                              {s.label}
                            </span>
                            {isTimeOfDay && (
                              <span className="rounded bg-[#1a241f] px-1.5 py-0.25 text-[10px] font-medium text-[#8a9b90]">
                                {getTimeOfDayPhase(val)}
                              </span>
                            )}
                          </div>
                          <div className="flex items-center gap-1">
                            {isModified && (
                              <button
                                type="button"
                                onClick={() => onResetParam(s.key)}
                                className="rounded p-0.5 text-[#5d6e63] hover:bg-[#19221e] hover:text-[#82d474] cursor-pointer"
                                aria-label={`Reset ${s.label}`}
                              >
                                <RotateCcw className="h-2.5 w-2.5" />
                              </button>
                            )}
                            <span className="min-w-[42px] text-right font-mono text-[11px] tabular-nums text-[#82d474]">
                              {s.fmt(val)}
                            </span>
                          </div>
                        </div>

                        {s.options ? (
                          <div
                            className="flex flex-wrap gap-1 pt-0.5"
                            role="group"
                            aria-label={s.label}
                          >
                            {s.options.map((optLabel, idx) => {
                              const active = Math.round(val) === idx;
                              return (
                                <button
                                  key={optLabel}
                                  type="button"
                                  onClick={() => onChangeParam(s.key, idx)}
                                  className={[
                                    'rounded-[5px] border px-2 py-1 text-[11px] font-medium transition whitespace-nowrap cursor-pointer',
                                    active
                                      ? 'border-[#66b858]/50 bg-[#66b858]/16 text-[#82d474]'
                                      : 'border-[#1f2b24] bg-[#0d1110] text-[#8a9b90] hover:border-[#2d3e34] hover:text-[#e3ebe5]',
                                  ].join(' ')}
                                >
                                  {optLabel}
                                </button>
                              );
                            })}
                          </div>
                        ) : (
                          <input
                            type="range"
                            className={
                              isTimeOfDay
                                ? 'studio-range studio-range-tod'
                                : 'studio-range'
                            }
                            min={s.min}
                            max={s.max}
                            step={s.step}
                            value={val}
                            onChange={(e) => onChangeParam(s.key, parseFloat(e.target.value))}
                          />
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </aside>
  );
};
