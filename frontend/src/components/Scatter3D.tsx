// Nube de puntos 3D en <canvas>, sin librerías: se gira arrastrando con el ratón.
// Proyección ortográfica: cada punto (x, y, z) se rota y se dibuja en 2D.
import { useEffect, useRef, useState } from 'react';
import { Group, Text } from '@mantine/core';

export interface Point3 { x: number; y: number; z: number; label: string; group: string }

const PALETTE = ['#4dabf7', '#ff922b', '#51cf66', '#f06595', '#cc5de8', '#ffd43b', '#20c997', '#ff6b6b'];

export default function Scatter3D({ points, height = 420 }: { points: Point3[]; height?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [angle, setAngle] = useState({ yaw: 0.6, pitch: -0.35 });
  const [hover, setHover] = useState<Point3 | null>(null);
  const drag = useRef<{ x: number; y: number } | null>(null);
  const groups = [...new Set(points.map((p) => p.group))];
  const colorOf = (g: string) => PALETTE[groups.indexOf(g) % PALETTE.length];
  const projected = useRef<{ p: Point3; sx: number; sy: number }[]>([]);

  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const w = cv.clientWidth;
    cv.width = w;
    cv.height = height;
    const ctx = cv.getContext('2d')!;
    ctx.clearRect(0, 0, w, height);
    const { yaw, pitch } = angle;
    const rot = (x: number, y: number, z: number) => {
      const x1 = x * Math.cos(yaw) + z * Math.sin(yaw);
      const z1 = -x * Math.sin(yaw) + z * Math.cos(yaw);
      const y1 = y * Math.cos(pitch) - z1 * Math.sin(pitch);
      const z2 = y * Math.sin(pitch) + z1 * Math.cos(pitch);
      return [x1, y1, z2];
    };
    const s = Math.min(w, height) * 0.4;
    const cx = w / 2;
    const cy = height / 2;
    // Ejes de referencia
    ctx.lineWidth = 1;
    ([[1, 0, 0, 'PC1'], [0, 1, 0, 'PC2'], [0, 0, 1, 'PC3']] as const).forEach(([x, y, z, name]) => {
      const [a, b] = rot(x, y, z);
      ctx.strokeStyle = 'rgba(128,128,128,0.5)';
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + a * s, cy - b * s);
      ctx.stroke();
      ctx.fillStyle = 'rgba(128,128,128,0.9)';
      ctx.font = '10px sans-serif';
      ctx.fillText(name, cx + a * s * 1.05, cy - b * s * 1.05);
    });
    const pts = points.map((p) => {
      const [a, b, d] = rot(p.x, p.y, p.z);
      return { p, sx: cx + a * s, sy: cy - b * s, d };
    }).sort((u, v) => u.d - v.d);    // los de detrás primero
    pts.forEach(({ p, sx, sy, d }) => {
      ctx.globalAlpha = 0.55 + 0.45 * ((d + 1) / 2);
      ctx.fillStyle = colorOf(p.group);
      ctx.beginPath();
      ctx.arc(sx, sy, hover === p ? 8 : 5 + d, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.globalAlpha = 1;
    projected.current = pts;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [points, angle, hover, height]);

  const onMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    if (drag.current) {
      setAngle((a) => ({ yaw: a.yaw + (x - drag.current!.x) * 0.01,
                         pitch: Math.max(-1.5, Math.min(1.5, a.pitch + (y - drag.current!.y) * 0.01)) }));
      drag.current = { x, y };
      return;
    }
    let best: Point3 | null = null;
    let dist = 12;
    for (const q of projected.current) {
      const d = Math.hypot(q.sx - x, q.sy - y);
      if (d < dist) { dist = d; best = q.p; }
    }
    setHover(best);
  };

  return (
    <div>
      <canvas ref={ref} style={{ width: '100%', height, cursor: drag.current ? 'grabbing' : 'grab', display: 'block' }}
        onMouseDown={(e) => { const r = e.currentTarget.getBoundingClientRect(); drag.current = { x: e.clientX - r.left, y: e.clientY - r.top }; }}
        onMouseUp={() => { drag.current = null; }} onMouseLeave={() => { drag.current = null; setHover(null); }}
        onMouseMove={onMove} />
      <Text size="sm" mih={22}>{hover ? `${hover.group} · ${hover.label}` : ''}</Text>
      <Group gap="md">
        {groups.map((g) => (
          <Group key={g} gap={4}>
            <span style={{ width: 10, height: 10, borderRadius: 5, background: colorOf(g), display: 'inline-block' }} />
            <Text size="xs">{g}</Text>
          </Group>
        ))}
      </Group>
    </div>
  );
}
