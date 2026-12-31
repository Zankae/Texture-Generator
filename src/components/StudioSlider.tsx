import React, { useEffect, useRef, useState } from 'react';
import { Minus, Plus } from 'lucide-react';

interface StudioSliderProps {
  value: number;
  min: number;
  max: number;
  step: number;
  /** Smallest adjustment increment for the - / + buttons (defaults to step) */
  fineStep?: number;
  disabled?: boolean;
  variant?: 'default' | 'tod';
  showStepButtons?: boolean;
  ariaLabel: string;
  ariaValueText?: string;
  onChange: (nextValue: number) => void;
}

function getDecimals(step: number): number {
  if (!Number.isFinite(step) || step <= 0) return 0;
  const s = step.toString();
  if (s.includes('e-')) {
    return parseInt(s.split('e-')[1], 10) || 0;
  }
  const dot = s.indexOf('.');
  return dot === -1 ? 0 : s.length - dot - 1;
}

function cleanFloat(v: number, step: number): number {
  const dec = Math.min(6, getDecimals(step));
  if (dec === 0) return Math.round(v);
  const factor = 10 ** dec;
  return Math.round(v * factor) / factor;
}

function snapToStep(raw: number, min: number, max: number, step: number): number {
  const clamped = Math.max(min, Math.min(max, raw));
  if (Math.abs(step - 1 / 60) < 1e-6) {
    const mins = Math.round(clamped * 60);
    const minM = Math.round(min * 60);
    const maxM = Math.round(max * 60);
    return Math.max(minM, Math.min(maxM, mins)) / 60;
  }
  const snapped = min + Math.round((clamped - min) / step) * step;
  return cleanFloat(Math.max(min, Math.min(max, snapped)), step);
}

function stepFineValue(
  current: number,
  dir: -1 | 1,
  min: number,
  max: number,
  fineStep: number
): number {
  if (Math.abs(fineStep - 1 / 60) < 1e-6) {
    const nextMinutes = Math.round(current * 60) + dir;
    const minM = Math.round(min * 60);
    const maxM = Math.round(max * 60);
    return Math.max(minM, Math.min(maxM, nextMinutes)) / 60;
  }
  const next = current + dir * fineStep;
  const bounded = Math.max(min, Math.min(max, next));
  return cleanFloat(bounded, fineStep);
}

function findScrollParent(el: HTMLElement | null): HTMLElement | null {
  let cur = el?.parentElement ?? null;
  while (cur) {
    const style = window.getComputedStyle(cur);
    if (
      (style.overflowY === 'auto' || style.overflowY === 'scroll') &&
      cur.scrollHeight > cur.clientHeight + 1
    ) {
      return cur;
    }
    cur = cur.parentElement;
  }
  return null;
}

export const StudioSlider: React.FC<StudioSliderProps> = React.memo(({
  value,
  min,
  max,
  step,
  fineStep,
  disabled = false,
  variant = 'default',
  showStepButtons = true,
  ariaLabel,
  ariaValueText,
  onChange,
}) => {
  const resolvedFineStep = fineStep ?? step;
  const hitAreaRef = useRef<HTMLDivElement | null>(null);
  const trackBarRef = useRef<HTMLDivElement | null>(null);
  const [isSliding, setIsSliding] = useState(false);

  const propsRef = useRef({
    value,
    min,
    max,
    step,
    fineStep: resolvedFineStep,
    disabled,
    onChange,
  });
  propsRef.current = {
    value,
    min,
    max,
    step,
    fineStep: resolvedFineStep,
    disabled,
    onChange,
  };

  // Prevent synthetic mouse/pointer events right after a touch sequence
  const lastTouchEndRef = useRef<number>(0);
  const mouseDragCleanupRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    return () => {
      mouseDragCleanupRef.current?.();
      mouseDragCleanupRef.current = null;
    };
  }, []);

  // Hold-to-repeat state for - / + buttons (auto-cancels on any touch scroll)
  const repeatRef = useRef<{
    timeoutId: number | null;
    intervalId: number | null;
    didRepeat: boolean;
    startX: number;
    startY: number;
  }>({
    timeoutId: null,
    intervalId: null,
    didRepeat: false,
    startX: 0,
    startY: 0,
  });

  const stopHoldRepeat = () => {
    const r = repeatRef.current;
    if (r.timeoutId !== null) {
      window.clearTimeout(r.timeoutId);
      r.timeoutId = null;
    }
    if (r.intervalId !== null) {
      window.clearInterval(r.intervalId);
      r.intervalId = null;
    }
  };

  useEffect(() => {
    return () => stopHoldRepeat();
  }, []);

  const emitFromClientX = (clientX: number) => {
    const bar = trackBarRef.current ?? hitAreaRef.current;
    if (!bar) return;
    const rect = bar.getBoundingClientRect();
    if (rect.width <= 0) return;
    const { min: lo, max: hi, step: st, value: cur, onChange: cb } = propsRef.current;
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    const next = snapToStep(lo + ratio * (hi - lo), lo, hi, st);
    if (Math.abs(next - cur) > 1e-6) {
      cb(next);
    }
  };

  // Native touch gesture disambiguation:
  // - Vertical swipe -> native scroll (never modifies slider value)
  // - Horizontal swipe -> locks slide mode and scrubs smoothly
  // - Single tap without scroll -> jumps directly to tapped track position
  useEffect(() => {
    const hitEl = hitAreaRef.current;
    if (!hitEl) return;

    let activeTouchId: number | null = null;
    let startX = 0;
    let startY = 0;
    let startScrollTop = 0;
    let scrollEl: HTMLElement | null = null;
    let mode: 'idle' | 'pending' | 'slide' | 'scroll' = 'idle';

    const findTouch = (list: TouchList, id: number): Touch | null => {
      for (let i = 0; i < list.length; i++) {
        if (list[i].identifier === id) return list[i];
      }
      return null;
    };

    const onTouchStart = (e: TouchEvent) => {
      if (propsRef.current.disabled) return;
      if (activeTouchId !== null || e.changedTouches.length === 0) return;
      const t = e.changedTouches[0];
      activeTouchId = t.identifier;
      startX = t.clientX;
      startY = t.clientY;
      scrollEl = findScrollParent(hitEl);
      startScrollTop = scrollEl ? scrollEl.scrollTop : 0;
      mode = 'pending';
    };

    const onTouchMove = (e: TouchEvent) => {
      if (activeTouchId === null) return;
      const t = findTouch(e.touches, activeTouchId);
      if (!t) return;

      if (mode === 'scroll') {
        return;
      }

      if (mode === 'pending') {
        // If parent list already scrolled (e.g. momentum or early native scroll), yield immediately
        if (scrollEl && Math.abs(scrollEl.scrollTop - startScrollTop) > 2) {
          mode = 'scroll';
          return;
        }

        const dx = t.clientX - startX;
        const dy = t.clientY - startY;
        const absX = Math.abs(dx);
        const absY = Math.abs(dy);

        // Favor vertical scroll whenever vertical intent matches or exceeds horizontal
        if (absY >= 6 && absY >= absX) {
          mode = 'scroll';
          return;
        }

        // Lock horizontal scrubbing once clearly moving left/right
        if (absX >= 7 && absX > absY * 1.15) {
          mode = 'slide';
          setIsSliding(true);
          if (e.cancelable) e.preventDefault();
          emitFromClientX(t.clientX);
        }
        return;
      }

      if (mode === 'slide') {
        if (e.cancelable) e.preventDefault();
        emitFromClientX(t.clientX);
      }
    };

    const onTouchEnd = (e: TouchEvent) => {
      if (activeTouchId === null) return;
      const t = findTouch(e.changedTouches, activeTouchId);
      if (!t) return;

      lastTouchEndRef.current = performance.now();

      if (mode === 'pending' && !propsRef.current.disabled) {
        const dist = Math.hypot(t.clientX - startX, t.clientY - startY);
        const scrollDelta = scrollEl ? Math.abs(scrollEl.scrollTop - startScrollTop) : 0;
        if (dist < 10 && scrollDelta < 3) {
          emitFromClientX(t.clientX);
        }
      }

      activeTouchId = null;
      scrollEl = null;
      mode = 'idle';
      setIsSliding(false);
    };

    const onTouchCancel = (e: TouchEvent) => {
      if (activeTouchId === null) return;
      const t = findTouch(e.changedTouches, activeTouchId);
      if (!t) return;
      lastTouchEndRef.current = performance.now();
      activeTouchId = null;
      scrollEl = null;
      mode = 'idle';
      setIsSliding(false);
    };

    hitEl.addEventListener('touchstart', onTouchStart, { passive: true });
    hitEl.addEventListener('touchmove', onTouchMove, { passive: false });
    hitEl.addEventListener('touchend', onTouchEnd, { passive: true });
    hitEl.addEventListener('touchcancel', onTouchCancel, { passive: true });

    return () => {
      hitEl.removeEventListener('touchstart', onTouchStart);
      hitEl.removeEventListener('touchmove', onTouchMove);
      hitEl.removeEventListener('touchend', onTouchEnd);
      hitEl.removeEventListener('touchcancel', onTouchCancel);
    };
  }, []);

  // Desktop mouse & pen instant click-and-drag handling
  const handleMousePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (disabled) return;
    if (e.pointerType === 'touch') return;
    if (performance.now() - lastTouchEndRef.current < 450) return;
    if (e.button !== 0) return;

    e.preventDefault();
    const target = e.currentTarget;
    const pointerId = e.pointerId;
    target.focus({ preventScroll: true });
    try {
      target.setPointerCapture(pointerId);
    } catch {
      // Ignore if pointer capture is unavailable
    }

    setIsSliding(true);
    emitFromClientX(e.clientX);

    mouseDragCleanupRef.current?.();

    const onMove = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      emitFromClientX(ev.clientX);
    };
    const cleanup = () => {
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
      window.removeEventListener('pointercancel', onUp);
      try {
        if (target.hasPointerCapture(pointerId)) {
          target.releasePointerCapture(pointerId);
        }
      } catch {
        // Ignore capture release errors
      }
      if (mouseDragCleanupRef.current === cleanup) {
        mouseDragCleanupRef.current = null;
      }
      setIsSliding(false);
    };
    const onUp = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      cleanup();
    };

    mouseDragCleanupRef.current = cleanup;
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
    window.addEventListener('pointercancel', onUp);
  };

  /** Returns false when the value is already at its limit */
  const applyFineDelta = (dir: -1 | 1): boolean => {
    const {
      value: cur,
      min: lo,
      max: hi,
      fineStep: fs,
      disabled: isDis,
      onChange: cb,
    } = propsRef.current;
    if (isDis) return false;
    const next = stepFineValue(cur, dir, lo, hi, fs);
    if (Math.abs(next - cur) <= 1e-6) return false;
    cb(next);
    return true;
  };

  const handleStepButtonPointerDown = (
    dir: -1 | 1,
    e: React.PointerEvent<HTMLButtonElement>
  ) => {
    if (disabled) return;
    if (e.pointerType === 'mouse' && e.button !== 0) return;
    stopHoldRepeat();
    repeatRef.current.didRepeat = false;
    repeatRef.current.startX = e.clientX;
    repeatRef.current.startY = e.clientY;

    // Delay hold-repeat enough that normal taps and scroll swipes never trigger it
    repeatRef.current.timeoutId = window.setTimeout(() => {
      repeatRef.current.didRepeat = true;
      applyFineDelta(dir);
      repeatRef.current.intervalId = window.setInterval(() => {
        // The button disables itself at min/max and then never reports pointerup
        if (!applyFineDelta(dir)) {
          stopHoldRepeat();
          repeatRef.current.didRepeat = false;
        }
      }, 85);
    }, 420);
  };

  const handleStepButtonPointerMove = (e: React.PointerEvent<HTMLButtonElement>) => {
    const r = repeatRef.current;
    if (r.timeoutId === null && r.intervalId === null) return;
    if (Math.hypot(e.clientX - r.startX, e.clientY - r.startY) > 6) {
      stopHoldRepeat();
    }
  };

  const handleStepButtonClick = (dir: -1 | 1) => {
    if (repeatRef.current.didRepeat) {
      repeatRef.current.didRepeat = false;
      return;
    }
    applyFineDelta(dir);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (disabled) return;
    const fine = resolvedFineStep;
    const coarse = Math.max(step, fine * 5);
    if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
      e.preventDefault();
      applyFineDelta(-1);
    } else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
      e.preventDefault();
      applyFineDelta(1);
    } else if (e.key === 'PageDown') {
      e.preventDefault();
      const next = snapToStep(value - coarse, min, max, fine);
      if (Math.abs(next - value) > 1e-6) onChange(next);
    } else if (e.key === 'PageUp') {
      e.preventDefault();
      const next = snapToStep(value + coarse, min, max, fine);
      if (Math.abs(next - value) > 1e-6) onChange(next);
    } else if (e.key === 'Home') {
      e.preventDefault();
      if (Math.abs(min - value) > 1e-6) onChange(min);
    } else if (e.key === 'End') {
      e.preventDefault();
      if (Math.abs(max - value) > 1e-6) onChange(max);
    }
  };

  const pct = max > min ? Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100)) : 0;
  const atMin = value <= min + 1e-6;
  const atMax = value >= max - 1e-6;

  const stepBtnClass =
    'inline-flex h-6.5 w-6.5 shrink-0 cursor-pointer select-none touch-pan-y items-center justify-center rounded-[5px] border border-[#1f2b24] bg-[#0d1110] text-[#98a89d] transition hover:border-[#2d3e34] hover:text-[#e3ebe5] active:border-[#66b858]/50 active:bg-[#66b858]/16 active:text-[#82d474] disabled:cursor-not-allowed disabled:opacity-30 md:h-5.5 md:w-5.5';

  return (
    <div className="flex items-center gap-1.5">
      {showStepButtons && (
        <button
          type="button"
          disabled={disabled || atMin}
          onPointerDown={(e) => handleStepButtonPointerDown(-1, e)}
          onPointerMove={handleStepButtonPointerMove}
          onPointerUp={stopHoldRepeat}
          onPointerCancel={stopHoldRepeat}
          onPointerLeave={stopHoldRepeat}
          onClick={() => handleStepButtonClick(-1)}
          className={stepBtnClass}
          aria-label={`Decrease ${ariaLabel}`}
          title={`Decrease ${ariaLabel}`}
        >
          <Minus className="h-3 w-3" />
        </button>
      )}

      <div
        ref={hitAreaRef}
        role="slider"
        tabIndex={disabled ? -1 : 0}
        aria-label={ariaLabel}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={value}
        aria-valuetext={ariaValueText}
        aria-disabled={disabled}
        onPointerDown={handleMousePointerDown}
        onKeyDown={handleKeyDown}
        className={[
          'studio-slider-hit relative flex flex-1 touch-pan-y select-none items-center px-2.5 outline-none focus-visible:ring-1 focus-visible:ring-[#66b858]/60 rounded',
          disabled ? 'cursor-not-allowed opacity-45' : 'cursor-pointer',
        ].join(' ')}
      >
        <div
          ref={trackBarRef}
          className={[
            'relative w-full rounded-full',
            variant === 'tod'
              ? 'studio-slider-track-tod'
              : 'studio-slider-track bg-[#233028]',
          ].join(' ')}
        >
          {variant !== 'tod' && (
            <div
              className="pointer-events-none absolute inset-y-0 left-0 rounded-full bg-[#66b858]/55"
              style={{ width: `${pct}%` }}
            />
          )}
          <div
            className={[
              'studio-slider-thumb pointer-events-none absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full border-[#0b140a] bg-[#66b858] transition-transform duration-100',
              isSliding ? 'scale-120 bg-[#82d474] shadow-[0_0_0_4px_rgba(102,184,88,0.22)]' : '',
            ].join(' ')}
            style={{ left: `${pct}%` }}
          />
        </div>
      </div>

      {showStepButtons && (
        <button
          type="button"
          disabled={disabled || atMax}
          onPointerDown={(e) => handleStepButtonPointerDown(1, e)}
          onPointerMove={handleStepButtonPointerMove}
          onPointerUp={stopHoldRepeat}
          onPointerCancel={stopHoldRepeat}
          onPointerLeave={stopHoldRepeat}
          onClick={() => handleStepButtonClick(1)}
          className={stepBtnClass}
          aria-label={`Increase ${ariaLabel}`}
          title={`Increase ${ariaLabel}`}
        >
          <Plus className="h-3 w-3" />
        </button>
      )}
    </div>
  );
});
