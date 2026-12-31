import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Minus, Plus, Scan } from 'lucide-react';
import type { ViewportCameraState } from '../engine/webglGrassEngine';

interface ZoomableCanvasViewportProps {
  textureResolution: number;
  /** When true, children (<canvas>) fills the viewport at screen size and renders via GPU camera transform */
  hardwareCameraMode?: boolean;
  onCameraChange?: (camera: ViewportCameraState) => void;
  /** Optional stage-aligned overlay (frame border, A/B snapshot, split wipe handle) transformed identically to stage */
  stageOverlaySlot?: React.ReactNode;
  topLeftSlot?: React.ReactNode;
  topCenterSlot?: React.ReactNode;
  overlaySlot?: React.ReactNode;
  hideZoomHud?: boolean;
  /** When true on phone (< md), shifts the compact Zoom HUD out of the bottom-right corner so it never collides with Compare/Animation bars */
  hasBottomHud?: boolean;
  bottomSlot?: React.ReactNode;
  children: React.ReactNode;
}

const MIN_ZOOM = 0.5;
const MAX_ZOOM = 32;
/** Below this viewport width the zoom HUD would cover the end of the centered map/preview bar */
const MIN_WIDTH_FOR_TOP_HUD = 860;

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

export const ZoomableCanvasViewport: React.FC<ZoomableCanvasViewportProps> = ({
  textureResolution,
  hardwareCameraMode = false,
  onCameraChange,
  stageOverlaySlot,
  topLeftSlot,
  topCenterSlot,
  overlaySlot,
  hideZoomHud = false,
  hasBottomHud = false,
  bottomSlot,
  children,
}) => {
  const viewportRef = useRef<HTMLElement | null>(null);

  // Measure the viewport so the displayed square canvas frame has an explicit pixel size
  // independent of internal canvas.width / canvas.height (16px up to genuine 8K).
  const [fitSide, setFitSide] = useState<number>(320);
  const [vpSize, setVpSize] = useState<{ width: number; height: number }>({
    width: 640,
    height: 640,
  });
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);

  // Written immediately rather than on render: several wheel/pointer events can arrive per frame and
  // each one has to build on the previous one
  const cameraRef = useRef({ zoom: 1, panX: 0, panY: 0 });
  const moveCamera = useCallback((nextZoom: number, panX: number, panY: number) => {
    cameraRef.current = { zoom: nextZoom, panX, panY };
    setZoom(nextZoom);
    setPan({ x: panX, y: panY });
  }, []);

  const pointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const pinchStartRef = useRef<{
    dist: number;
    zoom: number;
    panX: number;
    panY: number;
    midX: number;
    midY: number;
  } | null>(null);
  const dragStartRef = useRef<{
    x: number;
    y: number;
    panX: number;
    panY: number;
  } | null>(null);

  useEffect(() => {
    const vp = viewportRef.current;
    if (!vp) return;

    const updateSize = () => {
      const rect = vp.getBoundingClientRect();
      const pad = rect.width < 520 ? 10 : 32;
      const side = Math.max(120, Math.floor(Math.min(rect.width - pad, rect.height - pad)));
      setFitSide(side);
      setVpSize((prev) =>
        Math.abs(prev.width - rect.width) < 0.5 && Math.abs(prev.height - rect.height) < 0.5
          ? prev
          : { width: Math.max(1, rect.width), height: Math.max(1, rect.height) }
      );
    };

    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(vp);
    return () => ro.disconnect();
  }, []);

  // Synchronously push camera transform before paint so hardware-zoomed 8K canvas & CSS stage overlay stay frame-locked
  useLayoutEffect(() => {
    if (!onCameraChange) return;
    onCameraChange({
      zoom,
      panX: pan.x,
      panY: pan.y,
      fitSide,
      vpWidth: vpSize.width,
      vpHeight: vpSize.height,
      dpr: typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1,
    });
  }, [onCameraChange, zoom, pan.x, pan.y, fitSide, vpSize.width, vpSize.height, hardwareCameraMode]);

  const zoomAtPoint = useCallback((nextZoomRaw: number, clientX: number, clientY: number) => {
    const vp = viewportRef.current;
    if (!vp) return;
    const rect = vp.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;

    const { zoom: curZoom, panX, panY } = cameraRef.current;
    const nextZoom = clamp(nextZoomRaw, MIN_ZOOM, MAX_ZOOM);
    if (Math.abs(nextZoom - curZoom) < 0.0005) return;

    const px = clientX - cx;
    const py = clientY - cy;
    const ratio = nextZoom / curZoom;
    const nextPanX = px - (px - panX) * ratio;
    const nextPanY = py - (py - panY) * ratio;

    const snapToFit = nextZoom <= 1.01 && nextZoom >= 0.99;
    moveCamera(nextZoom, snapToFit ? 0 : nextPanX, snapToFit ? 0 : nextPanY);
  }, [moveCamera]);

  const resetFit = useCallback(() => {
    moveCamera(1, 0, 0);
  }, [moveCamera]);

  const zoomPixel1to1 = useCallback(() => {
    if (fitSide <= 0) return;
    // One texel per physical screen pixel, so Windows display scaling is taken into account
    const cssPerTexel = 1 / (window.devicePixelRatio || 1);
    moveCamera(clamp((textureResolution * cssPerTexel) / fitSide, MIN_ZOOM, MAX_ZOOM), 0, 0);
  }, [fitSide, textureResolution, moveCamera]);

  const stepZoom = useCallback(
    (factor: number) => {
      const vp = viewportRef.current;
      if (!vp) return;
      const rect = vp.getBoundingClientRect();
      zoomAtPoint(
        cameraRef.current.zoom * factor,
        rect.left + rect.width / 2,
        rect.top + rect.height / 2
      );
    },
    [zoomAtPoint]
  );

  // Wheel & trackpad pinch zoom directly on the image viewport
  useEffect(() => {
    const vp = viewportRef.current;
    if (!vp) return;

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      e.stopPropagation();
      const sensitivity = e.ctrlKey ? 0.01 : 0.0018;
      const factor = Math.exp(-e.deltaY * sensitivity);
      zoomAtPoint(cameraRef.current.zoom * factor, e.clientX, e.clientY);
    };

    vp.addEventListener('wheel', onWheel, { passive: false });
    return () => vp.removeEventListener('wheel', onWheel);
  }, [zoomAtPoint]);

  const handlePointerDown = (e: React.PointerEvent<HTMLElement>) => {
    if ((e.target as HTMLElement).closest('button, label, input, [data-no-pan]')) return;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic/detached pointer capture errors
    }
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 2) {
      const pts = Array.from(pointersRef.current.values());
      const dx = pts[1].x - pts[0].x;
      const dy = pts[1].y - pts[0].y;
      pinchStartRef.current = {
        dist: Math.hypot(dx, dy) || 1,
        zoom: cameraRef.current.zoom,
        panX: cameraRef.current.panX,
        panY: cameraRef.current.panY,
        midX: (pts[0].x + pts[1].x) / 2,
        midY: (pts[0].y + pts[1].y) / 2,
      };
      dragStartRef.current = null;
      setIsDragging(true);
    } else if (pointersRef.current.size === 1) {
      dragStartRef.current = {
        x: e.clientX,
        y: e.clientY,
        panX: cameraRef.current.panX,
        panY: cameraRef.current.panY,
      };
      pinchStartRef.current = null;
      setIsDragging(true);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLElement>) => {
    if (!pointersRef.current.has(e.pointerId)) return;
    pointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (pointersRef.current.size === 2 && pinchStartRef.current) {
      const vp = viewportRef.current;
      if (!vp) return;
      const rect = vp.getBoundingClientRect();
      const cx = rect.left + rect.width / 2;
      const cy = rect.top + rect.height / 2;

      const pts = Array.from(pointersRef.current.values());
      const curDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y) || 1;
      const curMidX = (pts[0].x + pts[1].x) / 2;
      const curMidY = (pts[0].y + pts[1].y) / 2;

      const start = pinchStartRef.current;
      const nextZoom = clamp(start.zoom * (curDist / start.dist), MIN_ZOOM, MAX_ZOOM);
      const ratio = nextZoom / start.zoom;

      const px = start.midX - cx;
      const py = start.midY - cy;
      const nextPanX = px - (px - start.panX) * ratio + (curMidX - start.midX);
      const nextPanY = py - (py - start.panY) * ratio + (curMidY - start.midY);

      moveCamera(nextZoom, nextPanX, nextPanY);
    } else if (pointersRef.current.size === 1 && dragStartRef.current) {
      const start = dragStartRef.current;
      moveCamera(
        cameraRef.current.zoom,
        start.panX + (e.clientX - start.x),
        start.panY + (e.clientY - start.y)
      );
    }
  };

  const handlePointerUpOrCancel = (e: React.PointerEvent<HTMLElement>) => {
    pointersRef.current.delete(e.pointerId);
    if (pointersRef.current.size === 1) {
      const remaining = Array.from(pointersRef.current.values())[0];
      dragStartRef.current = {
        x: remaining.x,
        y: remaining.y,
        panX: cameraRef.current.panX,
        panY: cameraRef.current.panY,
      };
      pinchStartRef.current = null;
    } else if (pointersRef.current.size === 0) {
      dragStartRef.current = null;
      pinchStartRef.current = null;
      setIsDragging(false);
    }
  };

  const handleDoubleClick = (e: React.MouseEvent<HTMLElement>) => {
    if ((e.target as HTMLElement).closest('button, label, input, [data-no-pan]')) return;
    if (Math.abs(cameraRef.current.zoom - 1) > 0.15) {
      resetFit();
    } else {
      zoomAtPoint(2.5, e.clientX, e.clientY);
    }
  };

  return (
    <main
      ref={viewportRef}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUpOrCancel}
      onPointerCancel={handlePointerUpOrCancel}
      onDoubleClick={handleDoubleClick}
      className={[
        'relative flex min-h-0 min-w-0 flex-1 items-center justify-center overflow-hidden select-none touch-none',
        isDragging ? 'cursor-grabbing' : 'cursor-grab',
      ].join(' ')}
      style={{
        background: 'radial-gradient(circle at center, #111814 0%, #080b0a 100%)',
      }}
    >
      {topLeftSlot}
      {topCenterSlot}

      {/* Minimal Floating Image Zoom HUD (moves to the bottom-right when the map bar needs the top row) */}
      {!hideZoomHud && (
        <div
          className={[
            'absolute right-2 z-20 flex items-center md:right-2.5',
            vpSize.width >= MIN_WIDTH_FOR_TOP_HUD ? 'top-2.5' : hasBottomHud ? 'top-10' : 'bottom-2',
          ].join(' ')}
        >
          <div
            className="inline-flex items-center gap-0.5 rounded-[7px] border border-[#1f2b24] bg-[#131917]/90 p-0.5 backdrop-blur-md"
            role="group"
            aria-label="Image Zoom"
          >
            <button
              type="button"
              onClick={() => stepZoom(1 / 1.35)}
              className="inline-flex h-6 w-6 items-center justify-center rounded-[5px] text-[#8a9b90] transition hover:bg-white/[0.05] hover:text-[#e3ebe5] cursor-pointer"
              aria-label="Zoom out"
            >
              <Minus className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={resetFit}
              className="min-w-[38px] rounded-[5px] px-1 py-1 text-center font-mono text-[10.5px] tabular-nums text-[#e3ebe5] transition hover:bg-white/[0.05] sm:min-w-[42px] sm:text-[11px] cursor-pointer"
              title="Reset zoom to fit"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              type="button"
              onClick={() => stepZoom(1.35)}
              className="inline-flex h-6 w-6 items-center justify-center rounded-[5px] text-[#8a9b90] transition hover:bg-white/[0.05] hover:text-[#e3ebe5] cursor-pointer"
              aria-label="Zoom in"
            >
              <Plus className="h-3.5 w-3.5" />
            </button>
            <div className="mx-0.5 h-3.5 w-px bg-[#1f2b24]" />
            <button
              type="button"
              onClick={zoomPixel1to1}
              className="inline-flex items-center gap-1 rounded-[5px] px-1.5 py-1 text-[10.5px] font-medium text-[#8a9b90] transition hover:bg-white/[0.05] hover:text-[#82d474] sm:text-[11px] cursor-pointer"
              title="Actual pixels (1:1)"
            >
              <Scan className="h-3 w-3" />
              <span>1:1</span>
            </button>
          </div>
        </div>
      )}

      {/* Stable Canvas Stage Container: NEVER unmounts when switching 16px–4K <-> genuine 8K */}
      <div
        className={
          hardwareCameraMode
            ? 'absolute inset-0 z-0 h-full w-full'
            : 'relative z-0 shrink-0 will-change-transform'
        }
        style={
          hardwareCameraMode
            ? undefined
            : {
                width: `${fitSide}px`,
                height: `${fitSide}px`,
                transform: `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`,
                transformOrigin: 'center center',
              }
        }
      >
        {children}
      </div>

      {/* Stage-aligned Overlay (frame border, A/B snapshot, split-compare wipe handle) */}
      {stageOverlaySlot && (
        <div className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center overflow-hidden">
          <div
            className="relative shrink-0 will-change-transform"
            style={{
              width: `${fitSide}px`,
              height: `${fitSide}px`,
              transform: `translate3d(${pan.x}px, ${pan.y}px, 0) scale(${zoom})`,
              transformOrigin: 'center center',
            }}
          >
            {stageOverlaySlot}
          </div>
        </div>
      )}

      {overlaySlot}
      {bottomSlot}
    </main>
  );
};
