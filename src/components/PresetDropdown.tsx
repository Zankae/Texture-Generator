import React, { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import {
  BookmarkPlus,
  Check,
  ChevronDown,
  Copy,
  Download,
  Heart,
  Pencil,
  RefreshCw,
  Sparkles,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import {
  TEXTURE_STYLE_BY_KEY,
  formatResolutionLabel,
  migrateLegacyStyle,
} from '../engine/schema';
import type { UserPreset } from '../presets/presetStore';

interface PresetDropdownProps<T> {
  presets: UserPreset<T>[];
  builtInPresets?: UserPreset<T>[];
  activePresetId: string | null;
  onSelectPreset: (preset: UserPreset<T>) => void;
  onToggleFavorite: (id: string) => void;
  onDeletePreset: (id: string) => void;
  onRenamePreset: (id: string, nextName: string) => void;
  onOverwritePreset: (id: string, thumbnail: string) => void;
  onDuplicatePreset: (preset: UserPreset<T>) => void;
  onExportPresetsJson: () => void;
  onImportPresetsJson: (jsonText: string) => { importedCount: number; error?: string };
  onRequestThumbnail: () => string;
  onSavePreset: (name: string, favorite: boolean, thumbnail: string) => void;
}

function PresetThumb<T>({
  preset,
  sizeClass,
}: {
  preset: UserPreset<T>;
  sizeClass: string;
}) {
  if (preset.thumbnail) {
    return (
      <img
        src={preset.thumbnail}
        alt=""
        className={[
          sizeClass,
          'shrink-0 rounded-md border border-white/10 object-cover',
          preset.resolution <= 128 ? '[image-rendering:pixelated]' : '',
        ].join(' ')}
      />
    );
  }
  if (preset.swatchColors) {
    const [c0, c1, c2] = preset.swatchColors;
    return (
      <div
        className={[sizeClass, 'shrink-0 rounded-md border border-white/12'].join(' ')}
        style={{
          background: `linear-gradient(135deg, ${c0} 0%, ${c1} 52%, ${c2} 100%)`,
        }}
      />
    );
  }
  return (
    <div
      className={[
        sizeClass,
        'shrink-0 rounded-md border border-dashed border-[#2d3e34] bg-[#0d1110]',
      ].join(' ')}
    />
  );
}

export function PresetDropdown<T>({
  presets,
  builtInPresets = [],
  activePresetId,
  onSelectPreset,
  onToggleFavorite,
  onDeletePreset,
  onRenamePreset,
  onOverwritePreset,
  onDuplicatePreset,
  onExportPresetsJson,
  onImportPresetsJson,
  onRequestThumbnail,
  onSavePreset,
}: PresetDropdownProps<T>) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [saveOpen, setSaveOpen] = useState(false);
  const [draftName, setDraftName] = useState('');
  const [draftFavorite, setDraftFavorite] = useState(false);
  const [draftThumb, setDraftThumb] = useState('');

  // Inline rename state
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingName, setEditingName] = useState('');
  // Brief inline feedback message inside the dropdown
  const [statusMsg, setStatusMsg] = useState<{ text: string; isError?: boolean } | null>(null);

  const containerRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const renameInputRef = useRef<HTMLInputElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const statusTimerRef = useRef<number | null>(null);

  const activeUserPreset = presets.find((p) => p.id === activePresetId) ?? null;
  const activeBuiltInPreset = builtInPresets.find((p) => p.id === activePresetId) ?? null;
  const activePreset = activeUserPreset ?? activeBuiltInPreset;

  const flashStatus = (text: string, isError = false) => {
    setStatusMsg({ text, isError });
    if (statusTimerRef.current !== null) {
      window.clearTimeout(statusTimerRef.current);
    }
    statusTimerRef.current = window.setTimeout(() => {
      statusTimerRef.current = null;
      setStatusMsg(null);
    }, 3200);
  };

  useEffect(() => {
    return () => {
      if (statusTimerRef.current !== null) {
        window.clearTimeout(statusTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (!menuOpen) {
      setEditingId(null);
      return;
    }
    const onPointerDown = (e: PointerEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        if (editingId) {
          setEditingId(null);
        } else {
          setMenuOpen(false);
        }
      }
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [menuOpen, editingId]);

  useEffect(() => {
    if (editingId) {
      const id = window.setTimeout(() => {
        renameInputRef.current?.focus();
        renameInputRef.current?.select();
      }, 20);
      return () => window.clearTimeout(id);
    }
  }, [editingId]);

  useEffect(() => {
    if (!saveOpen) return;
    const timerId = window.setTimeout(() => inputRef.current?.focus(), 30);
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setSaveOpen(false);
    };
    document.addEventListener('keydown', onKeyDown);
    return () => {
      window.clearTimeout(timerId);
      document.removeEventListener('keydown', onKeyDown);
    };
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

  const startRename = (preset: UserPreset<T>) => {
    setEditingId(preset.id);
    setEditingName(preset.name);
  };

  const commitRename = () => {
    if (!editingId) return;
    const cleaned = editingName.trim();
    if (cleaned) {
      onRenamePreset(editingId, cleaned);
      flashStatus(`Renamed to "${cleaned}"`);
    }
    setEditingId(null);
  };

  const handleOverwrite = (preset: UserPreset<T>) => {
    const thumb = onRequestThumbnail();
    onOverwritePreset(preset.id, thumb);
    flashStatus(`Updated "${preset.name}"`);
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === 'string' ? reader.result : '';
      const res = onImportPresetsJson(text);
      if (res.error) {
        flashStatus(res.error, true);
      } else if (res.importedCount === 0) {
        flashStatus('No valid presets found in file', true);
      } else {
        flashStatus(
          `Imported ${res.importedCount} ${res.importedCount === 1 ? 'preset' : 'presets'}`
        );
      }
    };
    reader.onerror = () => {
      flashStatus('Failed to read preset file', true);
    };
    reader.readAsText(file);
  };

  const totalCount = presets.length + builtInPresets.length;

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
          {activePreset ? (
            <PresetThumb preset={activePreset} sizeClass="h-4.5 w-4.5 md:h-5 md:w-5" />
          ) : (
            <span className="h-4.5 w-4.5 shrink-0 rounded-[4px] border border-dashed border-[#2d3e34] bg-[#0d1110] md:h-5 md:w-5" />
          )}
          <span className="truncate">
            {activePreset ? activePreset.name : `Presets (${totalCount})`}
          </span>
        </span>
        <ChevronDown
          className={[
            'h-3.5 w-3.5 shrink-0 text-[#8a9b90] transition-transform duration-150',
            menuOpen ? 'rotate-180' : '',
          ].join(' ')}
        />
      </button>

      {/* Quick Overwrite Active User Preset Button (shown when a user preset is active) */}
      {activeUserPreset && (
        <button
          type="button"
          onClick={() => handleOverwrite(activeUserPreset)}
          className="inline-flex h-6.5 w-6.5 shrink-0 items-center justify-center rounded-[7px] border border-[#d8b765]/45 bg-[#d8b765]/12 text-[#e6c97a] transition hover:bg-[#d8b765]/22 md:h-auto md:w-auto md:px-2 md:py-1.5 cursor-pointer"
          title={`Overwrite "${activeUserPreset.name}" with current settings`}
          aria-label={`Overwrite ${activeUserPreset.name}`}
        >
          <RefreshCw className="h-3.5 w-3.5" />
        </button>
      )}

      {/* Save New Preset Button */}
      <button
        type="button"
        onClick={openSaveDialog}
        className="inline-flex h-6.5 shrink-0 items-center justify-center gap-1 rounded-[7px] border border-[#66b858]/40 bg-[#66b858]/15 px-2 text-xs font-medium text-[#82d474] transition hover:bg-[#66b858]/25 md:h-auto md:px-2.5 md:py-1.5 cursor-pointer"
        title="Save current settings as a new preset"
        aria-label="Save new preset"
      >
        <BookmarkPlus className="h-3.5 w-3.5" />
        <span className="hidden md:inline">Save</span>
      </button>

      <input
        ref={fileInputRef}
        type="file"
        accept=".json,application/json"
        onChange={handleFileChange}
        className="hidden"
      />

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
              'fixed inset-x-3 top-1/2 z-50 flex max-h-[76dvh] -translate-y-1/2 flex-col overflow-hidden rounded-xl border border-[#2d3e34] bg-[#0d1110] shadow-2xl',
              'md:absolute md:inset-x-0 md:top-full md:mt-1.5 md:max-h-[min(480px,68vh)] md:translate-y-0 md:rounded-lg',
            ].join(' ')}
          >
            {/* Mobile Modal Header */}
            <div className="flex shrink-0 items-center justify-between border-b border-[#1f2b24] px-3 py-2 md:hidden">
              <span className="text-xs font-semibold text-[#e3ebe5]">
                Presets ({totalCount})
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

            {statusMsg && (
              <div
                className={[
                  'shrink-0 border-b px-3 py-1.5 text-[11px] font-medium',
                  statusMsg.isError
                    ? 'border-[#d95c5c]/30 bg-[#d95c5c]/12 text-[#f2a0a0]'
                    : 'border-[#66b858]/30 bg-[#66b858]/12 text-[#93e285]',
                ].join(' ')}
              >
                {statusMsg.text}
              </div>
            )}

            <div className="studio-scroll flex-1 overflow-y-auto p-1.5">
              {/* My Presets Section */}
              <div className="mb-1 flex items-center justify-between px-1.5 pt-0.5 pb-1">
                <span className="text-[10.5px] font-semibold tracking-wide text-[#7c9084] uppercase">
                  My Presets ({presets.length})
                </span>
                <button
                  type="button"
                  onClick={openSaveDialog}
                  className="inline-flex cursor-pointer items-center gap-1 rounded px-1.5 py-0.5 text-[10.5px] font-medium text-[#82d474] transition hover:bg-[#66b858]/15"
                >
                  <BookmarkPlus className="h-3 w-3" />
                  <span>New</span>
                </button>
              </div>

              {presets.length === 0 ? (
                <div className="mb-2.5 rounded-lg border border-dashed border-[#1f2b24] bg-[#101513] px-3 py-3 text-center text-[11px] text-[#7a8c80]">
                  No custom presets yet. Save your current texture or duplicate a starter biome.
                </div>
              ) : (
                <div className="mb-2.5 space-y-1">
                  {presets.map((preset) => {
                    const isActive = preset.id === activePresetId;
                    const isEditing = editingId === preset.id;
                    const resolvedStyle = migrateLegacyStyle(preset.style, preset.detailLevel);
                    const styleInfo =
                      TEXTURE_STYLE_BY_KEY[resolvedStyle] ?? TEXTURE_STYLE_BY_KEY.raw;
                    return (
                      <div
                        key={preset.id}
                        className={[
                          'group flex items-center gap-2 rounded-lg border p-1.5 transition',
                          isActive
                            ? 'border-[#66b858]/45 bg-[#66b858]/12'
                            : 'border-transparent hover:border-[#1f2b24] hover:bg-[#131917]',
                        ].join(' ')}
                      >
                        {isEditing ? (
                          <div className="flex min-w-0 flex-1 items-center gap-1.5">
                            <PresetThumb preset={preset} sizeClass="h-9 w-9" />
                            <input
                              ref={renameInputRef}
                              type="text"
                              value={editingName}
                              maxLength={36}
                              onChange={(e) => setEditingName(e.target.value)}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter') {
                                  e.preventDefault();
                                  commitRename();
                                } else if (e.key === 'Escape') {
                                  e.preventDefault();
                                  setEditingId(null);
                                }
                              }}
                              className="min-w-0 flex-1 rounded-md border border-[#66b858]/60 bg-[#0a0e0c] px-2 py-1 text-xs text-[#e3ebe5] outline-none"
                              aria-label="Rename preset"
                            />
                            <button
                              type="button"
                              onClick={commitRename}
                              className="inline-flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-md bg-[#66b858]/20 text-[#82d474] hover:bg-[#66b858]/30"
                              title="Save name"
                              aria-label="Save name"
                            >
                              <Check className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={() => setEditingId(null)}
                              className="inline-flex h-7 w-7 shrink-0 cursor-pointer items-center justify-center rounded-md text-[#8a9b90] hover:bg-[#19221e] hover:text-[#e3ebe5]"
                              title="Cancel rename"
                              aria-label="Cancel rename"
                            >
                              <X className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        ) : (
                          <>
                            <button
                              type="button"
                              onClick={() => {
                                onSelectPreset(preset);
                                setMenuOpen(false);
                              }}
                              className="flex min-w-0 flex-1 items-center gap-2 text-left cursor-pointer"
                            >
                              <PresetThumb preset={preset} sizeClass="h-9 w-9" />
                              <div className="min-w-0 flex-1">
                                <div className="truncate text-xs font-medium text-[#e3ebe5]">
                                  {preset.name}
                                </div>
                                <div className="mt-0.5 flex items-center gap-1 font-mono text-[10px] tabular-nums text-[#7a8c80]">
                                  <span>{styleInfo.shortLabel}</span>
                                  <span aria-hidden="true">·</span>
                                  <span>{formatResolutionLabel(preset.resolution)}</span>
                                  {preset.tile && (
                                    <span className="text-[#82d474]">· Tile</span>
                                  )}
                                </div>
                              </div>
                            </button>

                            <div className="flex shrink-0 items-center gap-0.5">
                              {/* Overwrite with current settings */}
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  handleOverwrite(preset);
                                }}
                                className="inline-flex h-6.5 w-6.5 items-center justify-center rounded-md text-[#6e8276] transition hover:bg-[#d8b765]/15 hover:text-[#e6c97a] cursor-pointer"
                                aria-label={`Overwrite ${preset.name}`}
                                title="Overwrite with current settings"
                              >
                                <RefreshCw className="h-3 w-3" />
                              </button>

                              {/* Rename inline */}
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  startRename(preset);
                                }}
                                className="inline-flex h-6.5 w-6.5 items-center justify-center rounded-md text-[#6e8276] transition hover:bg-[#19221e] hover:text-[#e3ebe5] cursor-pointer"
                                aria-label={`Rename ${preset.name}`}
                                title="Rename"
                              >
                                <Pencil className="h-3 w-3" />
                              </button>

                              {/* Duplicate */}
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onDuplicatePreset(preset);
                                  flashStatus(`Duplicated "${preset.name}"`);
                                }}
                                className="inline-flex h-6.5 w-6.5 items-center justify-center rounded-md text-[#6e8276] transition hover:bg-[#19221e] hover:text-[#e3ebe5] cursor-pointer"
                                aria-label={`Duplicate ${preset.name}`}
                                title="Duplicate"
                              >
                                <Copy className="h-3 w-3" />
                              </button>

                              {/* Favorite */}
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onToggleFavorite(preset.id);
                                }}
                                className={[
                                  'inline-flex h-6.5 w-6.5 items-center justify-center rounded-md transition cursor-pointer',
                                  preset.favorite
                                    ? 'text-[#f06878] hover:bg-[#f06878]/15'
                                    : 'text-[#6e8276] hover:bg-[#19221e] hover:text-[#e3ebe5]',
                                ].join(' ')}
                                aria-label={
                                  preset.favorite ? 'Remove favorite' : 'Add favorite'
                                }
                                title={preset.favorite ? 'Unfavorite' : 'Favorite'}
                              >
                                <Heart
                                  className={[
                                    'h-3 w-3',
                                    preset.favorite ? 'fill-current' : '',
                                  ].join(' ')}
                                />
                              </button>

                              {/* Delete */}
                              <button
                                type="button"
                                onClick={(e) => {
                                  e.stopPropagation();
                                  onDeletePreset(preset.id);
                                  flashStatus(`Deleted "${preset.name}"`);
                                }}
                                className="inline-flex h-6.5 w-6.5 items-center justify-center rounded-md text-[#6e8276] transition hover:bg-[#d95c5c]/15 hover:text-[#f08a8a] cursor-pointer"
                                aria-label={`Delete ${preset.name}`}
                                title="Delete"
                              >
                                <Trash2 className="h-3 w-3" />
                              </button>
                            </div>
                          </>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}

              {/* Starter Biomes Section */}
              {builtInPresets.length > 0 && (
                <>
                  <div className="mb-1 flex items-center gap-1.5 border-t border-[#1c2721] px-1.5 pt-2 pb-1">
                    <Sparkles className="h-3 w-3 text-[#82d474]" />
                    <span className="text-[10.5px] font-semibold tracking-wide text-[#7c9084] uppercase">
                      Starter Biomes ({builtInPresets.length})
                    </span>
                  </div>
                  <div className="space-y-1">
                    {builtInPresets.map((preset) => {
                      const isActive = preset.id === activePresetId;
                      const resolvedStyle = migrateLegacyStyle(
                        preset.style,
                        preset.detailLevel
                      );
                      const styleInfo =
                        TEXTURE_STYLE_BY_KEY[resolvedStyle] ?? TEXTURE_STYLE_BY_KEY.raw;
                      return (
                        <div
                          key={preset.id}
                          className={[
                            'group flex items-center gap-2 rounded-lg border p-1.5 transition',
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
                            className="flex min-w-0 flex-1 items-center gap-2 text-left cursor-pointer"
                          >
                            <PresetThumb preset={preset} sizeClass="h-8 w-8" />
                            <div className="min-w-0 flex-1">
                              <div className="truncate text-xs font-medium text-[#e3ebe5]">
                                {preset.name}
                              </div>
                              <div className="mt-0.5 flex items-center gap-1 font-mono text-[10px] tabular-nums text-[#7a8c80]">
                                <span>{styleInfo.shortLabel}</span>
                                <span aria-hidden="true">·</span>
                                <span>{formatResolutionLabel(preset.resolution)}</span>
                                {preset.tile && (
                                  <span className="text-[#82d474]">· Tile</span>
                                )}
                              </div>
                            </div>
                          </button>

                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              onDuplicatePreset(preset);
                              flashStatus(`Saved copy of "${preset.name}"`);
                            }}
                            className="inline-flex h-6.5 w-6.5 shrink-0 items-center justify-center rounded-md text-[#6e8276] transition hover:bg-[#19221e] hover:text-[#e3ebe5] cursor-pointer"
                            aria-label={`Copy ${preset.name} to My Presets`}
                            title="Save editable copy to My Presets"
                          >
                            <Copy className="h-3 w-3" />
                          </button>
                        </div>
                      );
                    })}
                  </div>
                </>
              )}
            </div>

            {/* Footer: JSON Import & Export */}
            <div className="flex shrink-0 items-center justify-between gap-2 border-t border-[#1f2b24] bg-[#0a0e0c] px-2.5 py-2">
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-md border border-[#1f2b24] bg-[#131917] px-2.5 py-1.5 text-[11px] font-medium text-[#c5d4c9] transition hover:border-[#2d3e34] hover:bg-[#19221e] hover:text-[#e3ebe5]"
              >
                <Upload className="h-3 w-3 text-[#82d474]" />
                <span>Import JSON</span>
              </button>
              <button
                type="button"
                disabled={presets.length === 0}
                onClick={() => {
                  onExportPresetsJson();
                  flashStatus(`Exported ${presets.length} presets`);
                }}
                className="inline-flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-md border border-[#1f2b24] bg-[#131917] px-2.5 py-1.5 text-[11px] font-medium text-[#c5d4c9] transition hover:border-[#2d3e34] hover:bg-[#19221e] hover:text-[#e3ebe5] disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Download className="h-3 w-3 text-[#82d474]" />
                <span>Export JSON</span>
              </button>
            </div>
          </div>
        </>
      )}

      {/* Save Preset Modal (portaled so it sits above header & all HUD layers) */}
      {saveOpen &&
        createPortal(
          <div
            role="dialog"
            aria-modal="true"
            className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs"
            onClick={() => setSaveOpen(false)}
          >
            <form
              onSubmit={handleSubmitSave}
              onClick={(e) => e.stopPropagation()}
              className="w-full max-w-xs rounded-xl border border-[#2d3e34] bg-[#0d1110] p-4 shadow-2xl"
            >
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-[#e3ebe5]">Save New Preset</h3>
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
                      className={[
                        'h-3.5 w-3.5',
                        draftFavorite ? 'fill-current' : '',
                      ].join(' ')}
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
