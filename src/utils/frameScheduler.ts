/**
 * Background-safe frame scheduling for long GPU renders, bakes and exports.
 *
 * `requestAnimationFrame` is suspended while the tab is hidden, which used to freeze a running
 * 8K / ZIP export the moment the user switched tabs. While visible we stay locked to rAF; while
 * hidden (or if the tab is hidden mid-wait) we continue through an unthrottled MessageChannel task.
 */

function postTask(run: () => void): void {
  if (typeof MessageChannel === 'undefined') {
    setTimeout(run, 0);
    return;
  }
  const channel = new MessageChannel();
  channel.port1.onmessage = () => {
    channel.port1.close();
    run();
  };
  channel.port2.postMessage(null);
}

/** Schedule `callback` for the next frame. Returns a cancel function. */
export function scheduleFrame(callback: (now: number) => void): () => void {
  let settled = false;
  let rafId = 0;

  const cleanup = () => {
    settled = true;
    if (rafId !== 0) cancelAnimationFrame(rafId);
    document.removeEventListener('visibilitychange', onVisibilityChange);
  };
  const run = () => {
    if (settled) return;
    cleanup();
    callback(performance.now());
  };
  function onVisibilityChange(): void {
    if (document.hidden) postTask(run);
  }

  if (document.hidden) {
    postTask(run);
  } else {
    document.addEventListener('visibilitychange', onVisibilityChange);
    rafId = requestAnimationFrame(run);
  }
  return cleanup;
}

/** Promise form of {@link scheduleFrame}, used to yield between export/bake steps. */
export function nextFrame(): Promise<void> {
  return new Promise((resolve) => {
    scheduleFrame(() => resolve());
  });
}
