import React, { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { BookmarkPlus, ChevronDown, Heart, Trash2, X } from 'lucide-react';
import {
  TEXTURE_STYLE_BY_KEY,
  formatResolutionLabel,
  migrateLegacyStyle,
} from '../engine/schema';
import type { UserPreset } from '../presets/presetStore';

interface PresetDropdownProps<T> {
  presets: UserPreset<T>[];
  activePresetId: string | null;
  onSelectPreset: (preset: UserPreset<T>) => void;
  onToggleFavorite: (id: string) => void;
  onDeletePreset: (id: string) => void;
  onRequestThumbnail: () => string;
  onSavePreset: (name: string, favorite: boolean, thumbnail: string) => void;
}

export function PresetDropdown<T>({
  presets,
  activePresetId,
  onSelectPreset,
  onToggleFavorite,
  onDeletePreset,
  onRequestThumbnail,
  onSavePreset,
}: PresetDropdownProps<T>) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [saveOpen, setSaveOpen] = useState(false);
  const [draftName, setDraftName] = useState('');
  const [draftFavorite, setDraftFavorite] = useState(false);
  const [draftThumb, setDraftThumb] = useState('');

  const containerRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const activePreset = presets.find((p) => p.id === activePresetId) ?? null;

  useEffect(() => {
    if (!menuOpen) return;
    const onPointerDown = (e: PointerEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMenuOpen(false);
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [menuOpen]);

  useEffect(() => {
    if (saveOpen) {
      window.setTimeout(() => inputRef.current?.focus(), 30);
    }
  }, [saveOpen]);

  const openSaveDialog = () => {
    setMenuOpen(false);
    setDraftThumb(onRequestThumbnail());
    setDraftName('');
    setDraftFavorite(false);
    setSaveOpen(true);
  };

  const handleSubmitSave = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = draftName.trim();
    if (!cleaned) return;
    onSavePreset(cleaned, draftFavorite, draftThumb);
    setSaveOpen(false);
  };

  return (
    <div ref={containerRef} className="relative flex items-center gap-1 md:gap-1.5">
      {/* Compact Dropdown Trigger */}
      <button
        type="button"
        onClick={() => setMenuOpen((v) => !v)}
        className="flex min-w-0 flex-1 items-center justify-between gap-1.5 rounded-[7px] border border-[#1f2b24] bg-[#131917] px-2 py-1 text-left text-[11.5px] font-medium text-[#e3ebe5] transition hover:border-[#2d3e34] hover:bg-[#19221e] md:gap-2 md:py-1.5 md:text-xs cursor-pointer"
        aria-expanded={menuOpen}
        aria-haspopup="listbox"
      >
        <span className="flex min-w-0 items-center gap-1.5 md:gap-2">
          {activePreset?.thumbnail ? (
            <img
              src={activePreset.thumbnail}
              alt=""
              className={[
                'h-4.5 w-4.5 shrink-0 rounded-[4px] border border-white/10 object-cover md:h-5 md:w-5',
                activePreset.resolution <= 128 ? '[image-rendering:pixelated]' : '',
              ].join(' ')}
            />
          ) : (
            <span className="h-4.5 w-4.5 shrink-0 rounded-[4px] border border-dashed border-[#2d3e34] bg-[#0d1110] md:h-5 md:w-5" />
          )}
          <span className="truncate">
            {activePreset ? activePreset.name : `Presets (${presets.length})`}
          </span>
        </span>
        <ChevronDown
          className={[
            'h-3.5 w-3.5 shrink-0 text-[#8a9b90] transition-transform duration-150',
            menuOpen ? 'rotate-180' : '',
          ].join(' ')}
        />
      </button>

      {/* Save Preset Button */}
      <button
        type="button"
        onClick={openSaveDialog}
        className="inline-flex h-6.5 shrink-0 items-center justify-center gap-1 rounded-[7px] border border-[#66b858]/40 bg-[#66b858]/15 px-2 text-xs font-medium text-[#82d474] transition hover:bg-[#66b858]/25 md:h-auto md:px-2.5 md:py-1.5 cursor-pointer"
        title="Save current preset"
        aria-label="Save current preset"
      >
        <BookmarkPlus className="h-3.5 w-3.5" />
        <span className="hidden md:inline">Save</span>
      </button>

      {/* Preset Picker: Centered modal on phone (<md), crisp anchored dropdown on tablet/desktop (md+) */}
      {menuOpen && (
        <>
          <div
            className="fixed inset-0 z-40 bg-black/65 backdrop-blur-[1px] md:hidden"
            onClick={() => setMenuOpen(false)}
            aria-hidden="true"
          />
          <div
            role="listbox"
            className={[
              'fixed inset-x-3 top-1/2 z-50 flex max-h-[72dvh] -translate-y-1/2 flex-col overflow-hidden rounded-xl border border-[#2d3e34] bg-[#0d1110] shadow-2xl',
              'md:absolute md:inset-x-0 md:top-full md:mt-1.5 md:max-h-[min(420px,62vh)] md:translate-y-0 md:rounded-lg',
            ].join(' ')}
          >
            <div className="flex shrink-0 items-center justify-between border-b border-[#1f2b24] px-3 py-2 md:hidden">
              <span className="text-xs font-semibold text-[#e3ebe5]">
                Presets ({presets.length})
              </span>
              <button
                type="button"
                onClick={() => setMenuOpen(false)}
                className="rounded-md p-1 text-[#8a9b90] hover:bg-[#19221e] hover:text-[#e3ebe5] cursor-pointer"
                aria-label="Close presets"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {presets.length === 0 ? (
              <div className="flex flex-col items-center gap-2.5 px-4 py-6 text-center">
                <span className="text-xs text-[#8a9b90]">No saved presets</span>
                <button
                  type="button"
                  onClick={openSaveDialog}
                  className="inline-flex items-center gap-1.5 rounded-md border border-[#66b858]/40 bg-[#66b858]/15 px-3 py-1.5 text-xs font-medium text-[#82d474] hover:bg-[#66b858]/25 cursor-pointer"
                >
                  <BookmarkPlus className="h-3.5 w-3.5" />
                  <span>Save Current</span>
                </button>
              </div>
            ) : (
              <div className="studio-scroll flex-1 overflow-y-auto p-1.5">
                {presets.map((preset) => {
                  const isActive = preset.id === activePresetId;
                  const resolvedStyle = migrateLegacyStyle(preset.style, preset.detailLevel);
                  const styleInfo = TEXTURE_STYLE_BY_KEY[resolvedStyle] ?? TEXTURE_STYLE_BY_KEY.raw;
                  return (
                    <div
                      key={preset.id}
                      className={[
                        'group mb-1 flex items-center gap-2.5 rounded-lg border p-1.5 transition last:mb-0',
                        isActive
                          ? 'border-[#66b858]/45 bg-[#66b858]/12'
                          : 'border-transparent hover:border-[#1f2b24] hover:bg-[#131917]',
                      ].join(' ')}
                    >
                      <button
                        type="button"
                        onClick={() => {
                          onSelectPreset(preset);
                          setMenuOpen(false);
                        }}
                        className="flex min-w-0 flex-1 items-center gap-2.5 text-left cursor-pointer"
                      >
                        {preset.thumbnail ? (
                          <img
                            src={preset.thumbnail}
                            alt=""
                            className={[
                              'h-11 w-11 shrink-0 rounded-md border border-white/10 object-cover',
                              preset.resolution <= 128 ? '[image-rendering:pixelated]' : '',
                            ].join(' ')}
                          />
                        ) : (
                          <div className="h-11 w-11 shrink-0 rounded-md border border-[#1f2b24] bg-[#131917]" />
                        )}
                        <div className="min-w-0 flex-1">
                          <div className="truncate text-xs font-medium text-[#e3ebe5]">
                            {preset.name}
                          </div>
                          <div className="mt-0.5 flex items-center gap-1.5 font-mono text-[10px] tabular-nums text-[#7a8c80]">
                            <span>{styleInfo.shortLabel}</span>
                            <span aria-hidden="true">·</span>
                            <span>{formatResolutionLabel(preset.resolution)}</span>
                            {preset.tile && (
                              <span className="text-[#82d474]">· Tile</span>
                            )}
                          </div>
                        </div>
                      </button>

                      {/* Favorite Heart Toggle */}
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onToggleFavorite(preset.id);
                        }}
                        className={[
                          'inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-md transition cursor-pointer',
                          preset.favorite
                            ? 'text-[#f06878] hover:bg-[#f06878]/15'
                            : 'text-[#5d6e63] hover:bg-[#19221e] hover:text-[#e3ebe5]',
                        ].join(' ')}
                        aria-label={
                          preset.favorite ? 'Remove favorite' : 'Add favorite'
                        }
                        title={preset.favorite ? 'Unfavorite' : 'Favorite'}
                      >
                        <Heart
                          className={[
                            'h-4 w-4',
                            preset.favorite ? 'fill-current' : '',
                          ].join(' ')}
                        />
                      </button>

                      {/* Delete Preset */}
                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onDeletePreset(preset.id);
                        }}
                        className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-md text-[#5d6e63] transition hover:bg-[#d95c5c]/15 hover:text-[#f08a8a] cursor-pointer"
                        aria-label={`Delete ${preset.name}`}
                        title="Delete"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </>
      )}

      {/* Save Preset Modal (portaled so it sits above header & all HUD layers) */}
      {saveOpen &&
        createPortal(
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs"
            onClick={() => setSaveOpen(false)}
          >
          <form
            onSubmit={handleSubmitSave}
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-xs rounded-xl border border-[#2d3e34] bg-[#0d1110] p-4 shadow-2xl"
          >
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-[#e3ebe5]">Save Preset</h3>
              <button
                type="button"
                onClick={() => setSaveOpen(false)}
                className="rounded-md p-1 text-[#8a9b90] hover:bg-[#19221e] hover:text-[#e3ebe5] cursor-pointer"
                aria-label="Close"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mt-3 flex items-center gap-3">
              {draftThumb ? (
                <img
                  src={draftThumb}
                  alt="Preview"
                  className="h-16 w-16 shrink-0 rounded-lg border border-white/12 object-cover"
                />
              ) : (
                <div className="h-16 w-16 shrink-0 rounded-lg border border-[#1f2b24] bg-[#131917]" />
              )}

              <div className="flex min-w-0 flex-1 flex-col gap-2">
                <input
                  ref={inputRef}
                  type="text"
                  value={draftName}
                  onChange={(e) => setDraftName(e.target.value)}
                  placeholder="Preset name"
                  maxLength={36}
                  className="w-full rounded-lg border border-[#2d3e34] bg-[#131917] px-2.5 py-2 text-xs text-[#e3ebe5] placeholder-[#5d6e63] outline-none focus:border-[#66b858]"
                />
                <button
                  type="button"
                  onClick={() => setDraftFavorite((v) => !v)}
                  className={[
                    'inline-flex items-center gap-1.5 self-start rounded-md border px-2 py-1 text-[11px] font-medium transition cursor-pointer',
                    draftFavorite
                      ? 'border-[#f06878]/50 bg-[#f06878]/15 text-[#f06878]'
                      : 'border-[#1f2b24] bg-[#131917] text-[#8a9b90] hover:text-[#e3ebe5]',
                  ].join(' ')}
                >
                  <Heart
                    className={['h-3.5 w-3.5', draftFavorite ? 'fill-current' : ''].join(
                      ' '
                    )}
                  />
                  <span>Favorite</span>
                </button>
              </div>
            </div>

            <div className="mt-4 flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => setSaveOpen(false)}
                className="rounded-lg border border-[#1f2b24] bg-[#131917] px-3 py-1.5 text-xs font-medium text-[#8a9b90] hover:text-[#e3ebe5] cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={!draftName.trim()}
                className="rounded-lg border border-[#82d474] bg-[#66b858] px-3.5 py-1.5 text-xs font-semibold text-[#081207] transition hover:bg-[#82d474] disabled:cursor-not-allowed disabled:opacity-45 cursor-pointer"
              >
                Save
              </button>
            </div>
          </form>
        </div>,
          document.body
        )}
    </div>
  );
}
