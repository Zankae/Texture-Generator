const NON_TEXT_INPUT_TYPES = new Set(['checkbox', 'range', 'button', 'file']);

/** Keys that keep their native meaning while a checkbox or range slider has focus */
const NATIVE_WIDGET_KEYS = new Set([' ', 'Tab', 'Home', 'End', 'PageUp', 'PageDown']);

/** Stepping through animation frames is the only single-key action that should auto-repeat */
const REPEATABLE_KEYS = new Set(['[', ']']);

/**
 * True when a keydown belongs to a form control, or is an auto-repeat of a one-shot shortcut
 * (holding R or S used to queue dozens of full renders and flush the undo history).
 */
export function shouldIgnoreShortcut(e: KeyboardEvent): boolean {
  const isUndoRedo = (e.metaKey || e.ctrlKey) && /^[zy]$/i.test(e.key);
  if (e.repeat && !REPEATABLE_KEYS.has(e.key) && !isUndoRedo) return true;

  const target = e.target;
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  if (target instanceof HTMLInputElement) {
    return NON_TEXT_INPUT_TYPES.has(target.type) ? NATIVE_WIDGET_KEYS.has(e.key) : true;
  }
  return target.tagName === 'TEXTAREA' || target.tagName === 'SELECT';
}
