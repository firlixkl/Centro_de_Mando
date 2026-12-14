// Nube de puntos 3D en <canvas>, sin librerías.
//
// Cómo se navega:
// - arrastrar con el ratón (o el dedo): girar;
// - rueda del ratón o los botones + / −: acercar y alejar;
// - clic en un punto: dejarlo marcado con su pregunta; clic en la leyenda: resaltar un grupo;
// - vistas rápidas (de frente, desde arriba, de lado) y «Centrar» para volver al principio.
//
// Para que se entienda dónde cae cada punto se dibuja una caja con suelo
// cuadriculado y, desde cada punto, una línea vertical hasta su «sombra» en el
// suelo: así se ve su altura y su posición aunque la vista esté girada.
//
// El dibujo va por requestAnimationFrame y el estado de la cámara vive en refs:
// arrastrar no provoca renders de React, solo repinta el lienzo.
import { useCallback, useEffect, useRef, useState } from 'react';
import { ActionIcon, Badge, Button, Group, Paper, Text, Tooltip } from '@mantine/core';
import { IconFocusCentered, IconMinus, IconPlus } from '@tabler/icons-react';

export interface Point3 { x: number; y: number; z: number; label: string; group: string }

const PALETTE = ['#4dabf7', '#ff922b', '#51cf66', '#f06595', '#cc5de8', '#ffd43b', '#20c997', '#ff6b6b',
  '#748ffc', '#a9e34b', '#e599f7', '#ffa8a8'];
const START = { yaw: 0.65, pitch: 0.45, zoom: 1 };
const VIEWS = {
  front: { yaw: 0, pitch: 0 },      // PC1 horizontal, PC2 vertical
  top: { yaw: 0, pitch: 1.5 },      // desde arriba: PC1 y PC3
  side: { yaw: Math.PI / 2, pitch: 0 },
} as const;

interface Cam { yaw: number; pitch: number; zoom: number }
interface Drawn { i: number; sx: number; sy: number; r: number }
export interface Scatter3DLabels {
  front: string; top: string; side: string; reset: string; help: string; zoomIn: string; zoomOut: string;
}

export default function Scatter3D({ points, explained = [], height = 460, labels }: {
  points: Point3[];
  explained?: number[];
  height?: number;
  labels?: Scatter3DLabels;
}) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const cam = useRef<Cam>({ ...START });
  const drag = useRef<{ x: number; y: number; id: number; moved: boolean } | null>(null);
  const drawn = useRef<Drawn[]>([]);
  const frame = useRef(0);
  const width = useRef(0);
  const [hover, setHover] = useState<number | null>(null);
  const [pinned, setPinned] = useState<number | null>(null);
  const [focus, setFocus] = useState<string | null>(null);   // grupo resaltado
  const hoverRef = useRef<number | null>(null);
  const pinnedRef = useRef<number | null>(null);
  const focusRef = useRef<string | null>(null);
  hoverRef.current = hover;
  pinnedRef.current = pinned;
  focusRef.current = focus;

  const groups = [...new Set(points.map((p) => p.group))];
  const colorOf = (g: string) => PALETTE[Math.max(0, groups.indexOf(g)) % PALETTE.length];
  const pct = (i: number) => (explained[i] != null ? ` (${Math.round(explained[i] * 100)} %)` : '');

  // Si cambian los puntos, lo marcado deja de tener sentido.
  useEffect(() => { setHover(null); setPinned(null); setFocus(null); }, [points]);

  // ------------------------------------------------------------------ dibujo
  const draw = useCallback(() => {
    const cv = canvas.current;
    const w = width.current;
    if (!cv || w <= 0) return;
    const dpr = window.devicePixelRatio || 1;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(height * dpr)) {
      cv.width = Math.round(w * dpr);
      cv.height = Math.round(height * dpr);
    }
    const ctx = cv.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, height);

    const { yaw, pitch, zoom } = cam.current;
    const cy0 = Math.cos(yaw), sy0 = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const scale = Math.min(w, height) * 0.25 * zoom;
    const cx = w / 2, cy = height / 2;
    // Rotación (giro horizontal y luego inclinación) y una perspectiva suave.
    const proj = (x: number, y: number, z: number) => {
      const x1 = x * cy0 + z * sy0;
      const z1 = -x * sy0 + z * cy0;
      const y1 = y * cp - z1 * sp;
      const depth = y * sp + z1 * cp;           // > 0: hacia el que mira
      const k = 1 / (1 - depth * 0.12);          // más cerca, un poco más grande
      return { sx: cx + x1 * scale * k, sy: cy - y1 * scale * k, depth, k };
    };
    const line = (a: { sx: number; sy: number }, b: { sx: number; sy: number }) => {
      ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
    };
    const text = getComputedStyle(cv).color || '#999';

    // Suelo cuadriculado (y = -1) y aristas de la caja.
    ctx.lineWidth = 1;
    ctx.strokeStyle = 'rgba(128,128,128,0.16)';
    for (let g = -1; g <= 1.0001; g += 0.5) {
      line(proj(g, -1, -1), proj(g, -1, 1));
      line(proj(-1, -1, g), proj(1, -1, g));
    }
    ctx.strokeStyle = 'rgba(128,128,128,0.3)';
    const c = [-1, 1];
    for (const a of c) for (const b of c) {
      line(proj(-1, a, b), proj(1, a, b));
      line(proj(a, -1, b), proj(a, 1, b));
      line(proj(a, b, -1), proj(a, b, 1));
    }
    // Los tres ejes salen de la misma esquina, más marcados, con su nombre al final
    // y cuánta variedad de las preguntas explica cada uno.
    const o = proj(-1, -1, -1);
    ctx.lineWidth = 2;
    ctx.strokeStyle = 'rgba(160,160,160,0.75)';
    line(o, proj(1, -1, -1)); line(o, proj(-1, 1, -1)); line(o, proj(-1, -1, 1));
    ctx.lineWidth = 1;
    ctx.font = '11px sans-serif';
    ctx.fillStyle = text;
    const axes: [number, number, number, string][] = [
      [1.18, -1, -1, `PC1${pct(0)}`], [-1, 1.15, -1, `PC2${pct(1)}`], [-1, -1, 1.18, `PC3${pct(2)}`]];
    axes.forEach(([x, y, z, name]) => { const p = proj(x, y, z); ctx.fillText(name, p.sx - 14, p.sy); });

    // Puntos, de atrás hacia delante, con su sombra en el suelo.
    const items = points.map((p, i) => {
      const at = proj(p.x, p.y, p.z);
      return { i, p, at, floor: proj(p.x, -1, p.z) };
    }).filter((it) => Number.isFinite(it.at.sx) && Number.isFinite(it.at.sy))
      .sort((u, v) => u.at.depth - v.at.depth);
    const out: Drawn[] = [];
    for (const { i, p, at, floor } of items) {
      const dim = focusRef.current !== null && focusRef.current !== p.group;
      const color = colorOf(p.group);
      ctx.globalAlpha = dim ? 0.06 : 0.22;
      ctx.strokeStyle = color;
      line(at, floor);
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.ellipse(floor.sx, floor.sy, 3, 1.5, 0, 0, Math.PI * 2); ctx.fill();
      const special = i === hoverRef.current || i === pinnedRef.current;
      const r = Math.max(2.5, Math.min(10, (special ? 8 : 5) * at.k));
      ctx.globalAlpha = dim ? 0.15 : 0.6 + 0.4 * Math.max(0, Math.min(1, (at.depth + 1.7) / 3.4));
      ctx.beginPath(); ctx.arc(at.sx, at.sy, r, 0, Math.PI * 2); ctx.fill();
      if (special) {
        ctx.globalAlpha = 1;
        ctx.lineWidth = 2; ctx.strokeStyle = text;
        ctx.beginPath(); ctx.arc(at.sx, at.sy, r + 2, 0, Math.PI * 2); ctx.stroke();
        ctx.lineWidth = 1;
      }
      out.push({ i, sx: at.sx, sy: at.sy, r });
    }
    ctx.globalAlpha = 1;
    // Etiqueta del punto marcado, junto al punto.
    const pin = pinnedRef.current;
    if (pin !== null && points[pin]) {
      const d = out.find((o) => o.i === pin);
      if (d) {
        const label = points[pin].label.length > 70 ? `${points[pin].label.slice(0, 68)}…` : points[pin].label;
        ctx.font = '12px sans-serif';
        const tw = ctx.measureText(label).width;
        const bx = Math.min(Math.max(4, d.sx + 12), w - tw - 12);
        const by = Math.max(18, d.sy - 12);
        ctx.fillStyle = 'rgba(20,20,20,0.85)';
        ctx.fillRect(bx - 4, by - 14, tw + 8, 20);
        ctx.fillStyle = '#fff';
        ctx.fillText(label, bx, by);
      }
    }
    drawn.current = out.reverse();   // los de delante primero, para elegir con el ratón
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [points, explained, height]);

  const redraw = useCallback(() => {
    if (frame.current) return;
    frame.current = requestAnimationFrame(() => {
      frame.current = 0;
      try { draw(); } catch (e) { console.error('Scatter3D', e); }   // un fallo de dibujo no tumba la página
    });
  }, [draw]);

  useEffect(() => { redraw(); }, [redraw, hover, pinned, focus]);
  // Al desmontar (o en el doble montaje de React en desarrollo) se cancela el dibujo
  // pendiente y se deja el contador a 0: si no, `redraw` creería que aún hay uno
  // en cola y no volvería a pintar nunca.
  useEffect(() => () => { cancelAnimationFrame(frame.current); frame.current = 0; }, []);

  // Ancho real del contenedor (también al cambiar el tamaño de la ventana).
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => { width.current = el.clientWidth; redraw(); });
    ro.observe(el);
    width.current = el.clientWidth;
    redraw();
    return () => ro.disconnect();
  }, [redraw]);

  const zoomBy = useCallback((f: number) => {
    cam.current.zoom = Math.max(0.4, Math.min(5, cam.current.zoom * f));
    redraw();
  }, [redraw]);

  // Rueda: zoom. Se registra a mano para poder evitar que la página haga scroll.
  useEffect(() => {
    const cv = canvas.current;
    if (!cv) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      zoomBy(e.deltaY < 0 ? 1.12 : 1 / 1.12);
    };
    cv.addEventListener('wheel', onWheel, { passive: false });
    return () => cv.removeEventListener('wheel', onWheel);
  }, [zoomBy]);

  const setView = (v: { yaw: number; pitch: number }) => {
    cam.current = { ...cam.current, ...v };
    redraw();
  };

  // ---------------------------------------------------------------- ratón
  const pick = (x: number, y: number) => {
    for (const d of drawn.current) if (Math.hypot(d.sx - x, d.sy - y) <= d.r + 4) return d.i;
    return null;
  };
  const local = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };
  const onDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.preventDefault();   // sin esto, arrastrar selecciona texto de la página y el navegador «se lleva» la selección
    try { e.currentTarget.setPointerCapture(e.pointerId); } catch { /* puntero ya liberado */ }
    const { x, y } = local(e);
    drag.current = { x, y, id: e.pointerId, moved: false };
  };
  const onMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const { x, y } = local(e);
    const d = drag.current;
    if (d && d.id === e.pointerId) {
      const dx = x - d.x, dy = y - d.y;
      if (Math.abs(dx) + Math.abs(dy) > 2) d.moved = true;
      cam.current.yaw += dx * 0.008;
      cam.current.pitch = Math.max(-1.5, Math.min(1.5, cam.current.pitch + dy * 0.008));
      d.x = x; d.y = y;
      redraw();
      return;
    }
    const found = pick(x, y);
    if (found !== hoverRef.current) setHover(found);
  };
  const onUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const d = drag.current;
    drag.current = null;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    if (d && !d.moved && e.type === 'pointerup') {   // clic sin arrastrar: marcar o desmarcar un punto
      const { x, y } = local(e);
      // Se marca el que está resaltado bajo el ratón (lo que el usuario ve) o, si no hay, el más cercano.
      const found = hoverRef.current ?? pick(x, y);
      setPinned((p) => (found === null || found === p ? null : found));
    }
  };

  const shown = pinned ?? hover;
  const L = labels;
  return (
    <div>
      <Group gap="xs" mb={6}>
        <Button size="compact-xs" variant="default" onClick={() => setView(VIEWS.front)}>{L?.front ?? 'Front'}</Button>
        <Button size="compact-xs" variant="default" onClick={() => setView(VIEWS.top)}>{L?.top ?? 'Top'}</Button>
        <Button size="compact-xs" variant="default" onClick={() => setView(VIEWS.side)}>{L?.side ?? 'Side'}</Button>
        <Tooltip label={L?.zoomOut ?? 'Zoom out'}>
          <ActionIcon size="sm" variant="default" onClick={() => zoomBy(1 / 1.25)}><IconMinus size={14} /></ActionIcon>
        </Tooltip>
        <Tooltip label={L?.zoomIn ?? 'Zoom in'}>
          <ActionIcon size="sm" variant="default" onClick={() => zoomBy(1.25)}><IconPlus size={14} /></ActionIcon>
        </Tooltip>
        <Button size="compact-xs" variant="default" leftSection={<IconFocusCentered size={14} />}
          onClick={() => { cam.current = { ...START }; setPinned(null); setFocus(null); redraw(); }}>
          {L?.reset ?? 'Reset'}
        </Button>
      </Group>
      <div ref={wrap} style={{ width: '100%' }}>
        <canvas ref={canvas}
          style={{ width: '100%', height, display: 'block', cursor: hover !== null ? 'pointer' : 'grab',
                   touchAction: 'none', userSelect: 'none', color: 'var(--mantine-color-dimmed)' }}
          onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerCancel={onUp}
          onPointerLeave={() => { if (!drag.current) setHover(null); }} />
      </div>
      <Paper withBorder p={6} mih={34} mt={4}>
        {shown !== null && points[shown] ? (
          <Group gap={6} wrap="nowrap">
            <Badge size="xs" variant="filled" style={{ background: colorOf(points[shown].group), flexShrink: 0 }}>
              {points[shown].group}
            </Badge>
            <Text size="sm" lineClamp={2}>{points[shown].label}</Text>
          </Group>
        ) : <Text size="xs" c="dimmed">{L?.help}</Text>}
      </Paper>
      <Group gap="xs" mt={6}>
        {groups.map((g) => (
          <Badge key={g} size="sm" variant={focus === null || focus === g ? 'light' : 'outline'} color="gray"
            style={{ cursor: 'pointer', opacity: focus === null || focus === g ? 1 : 0.45, textTransform: 'none' }}
            leftSection={<span style={{ width: 9, height: 9, borderRadius: 5, background: colorOf(g), display: 'inline-block' }} />}
            onClick={() => setFocus((f) => (f === g ? null : g))}>
            {g} · {points.filter((p) => p.group === g).length}
          </Badge>
        ))}
      </Group>
    </div>
  );
}
