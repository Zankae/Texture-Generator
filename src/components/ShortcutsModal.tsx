import React, { useEffect } from 'react';
import { createPortal } from 'react-dom';
import { Keyboard, X } from 'lucide-react';

interface ShortcutsModalProps {
  open: boolean;
  onClose: () => void;
}

interface ShortcutRow {
  keys: string[];
  label: string;
}

const SHORTCUT_GROUPS: { title: string; items: ShortcutRow[] }[] = [
  {
    title: 'PBR Channels & Preview',
    items: [
      { keys: ['1', '–', '5'], label: 'Switch PBR map (Color, Normal, Height, Rough, AO)' },
      { keys: ['Tab'], label: 'Toggle 3D Material Preview' },
      { keys: ['C'], label: 'Toggle Split-Screen Compare' },
      { keys: ['M'], label: 'Toggle 2-Material Blend Preview' },
      { keys: ['T'], label: 'Toggle Seamless Tileable' },
      { keys: ['G'], label: 'Cycle Tile Preview Grid (1×1–4×4)' },
      { keys: ['B'], label: 'Toggle Controls Sidebar' },
    ],
  },
  {
    title: 'Editing & History',
    items: [
      { keys: ['Ctrl', 'Z'], label: 'Undo parameter or workspace edit' },
      { keys: ['Ctrl', 'Shift', 'Z'], label: 'Redo (or Ctrl + Y)' },
      { keys: ['R'], label: 'Randomize unlocked parameters' },
      { keys: ['S'], label: 'Generate new random seed' },
    ],
  },
  {
    title: 'Animation & Dialogs',
    items: [
      { keys: ['Space'], label: 'Play / Pause wind animation loop' },
      { keys: ['['], label: 'Step to previous animation frame' },
      { keys: [']'], label: 'Step to next animation frame' },
      { keys: ['?'], label: 'Open / Close this shortcuts guide' },
      { keys: ['Esc'], label: 'Close modal or exit Compare mode' },
    ],
  },
];

export const ShortcutsModal: React.FC<ShortcutsModalProps> = ({ open, onClose }) => {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return createPortal(
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-xs"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Keyboard Shortcuts"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="w-full max-w-lg overflow-hidden rounded-xl border border-[#2d3e34] bg-[#0d1110] shadow-2xl"
      >
        <div className="flex items-center justify-between border-b border-[#1f2b24] px-4 py-3">
          <div className="flex items-center gap-2">
            <Keyboard className="h-4 w-4 text-[#82d474]" />
            <h2 className="text-sm font-semibold text-[#e3ebe5]">Keyboard Shortcuts</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-md p-1 text-[#8a9b90] transition hover:bg-[#19221e] hover:text-[#e3ebe5] cursor-pointer"
            aria-label="Close shortcuts"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="studio-scroll max-h-[72dvh] space-y-4 overflow-y-auto p-4">
          {SHORTCUT_GROUPS.map((group) => (
            <div key={group.title}>
              <div className="mb-2 text-[10.5px] font-semibold tracking-wider text-[#7c9084] uppercase">
                {group.title}
              </div>
              <div className="divide-y divide-[#18211c] rounded-lg border border-[#1f2b24] bg-[#121815]">
                {group.items.map((item) => (
                  <div
                    key={item.label}
                    className="flex items-center justify-between gap-3 px-3 py-2 text-xs"
                  >
                    <span className="text-[#c8d8cd]">{item.label}</span>
                    <span className="inline-flex shrink-0 items-center gap-1">
                      {item.keys.map((k, idx) =>
                        k === '–' ? (
                          <span key={idx} className="text-[11px] text-[#6d8074]">
                            –
                          </span>
                        ) : (
                          <kbd
                            key={idx}
                            className="inline-flex min-w-[24px] items-center justify-center rounded-[5px] border border-[#2b3b32] bg-[#0a0f0d] px-1.5 py-0.5 font-mono text-[10.5px] font-semibold text-[#92e084] shadow-[0_1px_0_rgba(255,255,255,0.06)]"
                          >
                            {k}
                          </kbd>
                        )
                      )}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          ))}
          <p className="text-[11px] text-[#73867b]">
            Tip: Use <span className="font-mono text-[#a9c4b0]">⌘</span> instead of{' '}
            <span className="font-mono text-[#a9c4b0]">Ctrl</span> on macOS. Shortcuts pause
            automatically while typing in inputs.
          </p>
        </div>
      </div>
    </div>,
    document.body
  );
};
