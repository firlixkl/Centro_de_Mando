// Gráfica de líneas en SVG, sin librerías: eje X numérico, una sola escala Y,
// leyenda, etiqueta al final de cada línea y cruz con tooltip al pasar el ratón.
import { useState } from 'react';
import { Box, Group, Paper, Stack, Text, useComputedColorScheme } from '@mantine/core';
import { useElementSize } from '@mantine/hooks';

export interface Series {
  key: string;
  label: string;
}

interface Props {
  title: string;
  xLabel: string;
  points: Record<string, number | undefined>[];
  series: Series[];               // máx. 2: entrenamiento y validación
  format?: (v: number) => string;
  height?: number;
  bounds?: [number, number];      // límites reales de la métrica (p. ej. 0–1 en exactitud)
  marker?: number;                // línea vertical fija (p. ej. el umbral elegido)
  xFormat?: (v: number) => string;
}

// Paleta categórica validada (azul, naranja), un tono por modo claro/oscuro.
const COLORS = {
  light: ['#257de0', '#f47230'],
  dark: ['#338ced', '#e76624'],
};

const M = { top: 12, right: 92, bottom: 34, left: 52 };

function niceTicks(min: number, max: number, count = 4, integer = false): number[] {
  if (min === max) return [min];
  const raw = Math.max((max - min) / count, integer ? 1 : 0);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const ticks = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) ticks.push(+v.toFixed(10));
  return ticks;
}

export default function LineChart({ title, xLabel, points, series, format = (v) => v.toFixed(3), height = 220, bounds, marker, xFormat = (v) => v.toLocaleString() }: Props) {
  const { ref, width } = useElementSize();
  const scheme = useComputedColorScheme('dark');
  const colors = COLORS[scheme];
  const [hover, setHover] = useState<number | null>(null);

  const xs = points.map((p) => p.x as number);
  const values = points.flatMap((p) => series.map((s) => p[s.key])).filter((v): v is number => v != null);
  const w = Math.max(width - M.left - M.right, 10);
  const h = height - M.top - M.bottom;

  let yMin = Math.min(...values);
  let yMax = Math.max(...values);
  if (yMin === yMax) { yMin -= 0.5; yMax += 0.5; }
  const pad = (yMax - yMin) * 0.08;
  yMin -= pad; yMax += pad;
  if (bounds) { yMin = Math.max(yMin, bounds[0]); yMax = Math.min(yMax, bounds[1]); }
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const sx = (x: number) => (xMax === xMin ? w / 2 : ((x - xMin) / (xMax - xMin)) * w);
  const sy = (y: number) => h - ((y - yMin) / (yMax - yMin)) * h;

  const onMove = (e: React.MouseEvent<SVGRectElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - box.left;
    let best = 0;
    xs.forEach((x, i) => { if (Math.abs(sx(x) - px) < Math.abs(sx(xs[best]) - px)) best = i; });
    setHover(best);
  };

  const hp = hover != null ? points[hover] : null;

  // Posición vertical de la etiqueta final de cada serie, separadas si se pisan.
  const endY: Record<string, number> = {};
  const ends = series
    .map((s) => {
      const pts = points.filter((p) => p[s.key] != null);
      return pts.length ? { key: s.key, y: sy(pts[pts.length - 1][s.key] as number) } : null;
    })
    .filter((e): e is { key: string; y: number } => e !== null)
    .sort((a, b) => a.y - b.y);
  ends.forEach((e, i) => {
    endY[e.key] = i > 0 ? Math.max(e.y, endY[ends[i - 1].key] + 13) : e.y;
  });

  return (
    <Stack gap={4}>
      <Group justify="space-between">
        <Text size="sm" fw={500}>{title}</Text>
        <Group gap="md">
          {series.map((s, i) => (
            <Group key={s.key} gap={6}>
              <Box w={14} h={3} style={{ background: colors[i], borderRadius: 2 }} />
              <Text size="xs" c="dimmed">{s.label}</Text>
            </Group>
          ))}
        </Group>
      </Group>
      <Box ref={ref} pos="relative">
        {points.length > 0 && width > 0 && (
          <svg width={width} height={height} role="img" aria-label={title}>
            <g transform={`translate(${M.left},${M.top})`}>
              {niceTicks(yMin, yMax).map((t) => (
                <g key={t}>
                  <line x1={0} x2={w} y1={sy(t)} y2={sy(t)} stroke="var(--mantine-color-default-border)" strokeWidth={1} />
                  <text x={-8} y={sy(t)} dy="0.32em" textAnchor="end" fontSize={11} fill="var(--mantine-color-dimmed)">{format(t)}</text>
                </g>
              ))}
              {niceTicks(xMin, xMax, Math.min(6, xs.length), xs.every(Number.isInteger)).map((t) => (
                <text key={t} x={sx(t)} y={h + 16} textAnchor="middle" fontSize={11} fill="var(--mantine-color-dimmed)">
                  {Number.isInteger(t) ? t.toLocaleString() : t}
                </text>
              ))}
              <text x={w / 2} y={h + 30} textAnchor="middle" fontSize={11} fill="var(--mantine-color-dimmed)">{xLabel}</text>

              {series.map((s, i) => {
                const pts = points.filter((p) => p[s.key] != null);
                if (!pts.length) return null;
                const d = pts.map((p, j) => `${j ? 'L' : 'M'}${sx(p.x as number)},${sy(p[s.key] as number)}`).join('');
                const last = pts[pts.length - 1];
                return (
                  <g key={s.key}>
                    <path d={d} fill="none" stroke={colors[i]} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
                    {pts.length <= 40 && pts.map((p) => (
                      <circle key={p.x} cx={sx(p.x as number)} cy={sy(p[s.key] as number)} r={3}
                        fill={colors[i]} stroke="var(--mantine-color-body)" strokeWidth={2} />
                    ))}
                    <text x={sx(last.x as number) + 8} y={endY[s.key]} dy="0.32em" fontSize={11}
                      fill="var(--mantine-color-text)">{s.label}</text>
                  </g>
                );
              })}

              {marker != null && (
                <line x1={sx(marker)} x2={sx(marker)} y1={0} y2={h}
                  stroke="var(--mantine-color-text)" strokeWidth={1.5} />
              )}
              {hp && (
                <line x1={sx(hp.x as number)} x2={sx(hp.x as number)} y1={0} y2={h}
                  stroke="var(--mantine-color-dimmed)" strokeDasharray="3 3" />
              )}
              <rect width={w} height={h} fill="transparent" onMouseMove={onMove} onMouseLeave={() => setHover(null)} />
            </g>
          </svg>
        )}
        {hp && (
          <Paper withBorder shadow="sm" p={6} pos="absolute" top={4}
            style={{ left: Math.min(M.left + sx(hp.x as number) + 10, width - 170), pointerEvents: 'none' }}>
            <Text size="xs" fw={600}>{xLabel}: {xFormat(hp.x as number)}</Text>
            {series.map((s, i) => hp[s.key] != null && (
              <Group key={s.key} gap={6}>
                <Box w={8} h={8} style={{ background: colors[i], borderRadius: 4 }} />
                <Text size="xs">{s.label}: {format(hp[s.key] as number)}</Text>
              </Group>
            ))}
          </Paper>
        )}
      </Box>
    </Stack>
  );
}
