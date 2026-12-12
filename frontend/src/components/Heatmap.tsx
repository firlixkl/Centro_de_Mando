// Mapa de calor genérico en <canvas>: filas × columnas con un valor cada celda.
// Pasar el ratón por encima dice qué celda es y cuánto vale.
import { useEffect, useRef, useState } from 'react';
import { Text } from '@mantine/core';

interface Props {
  values: number[][];                 // [fila][columna]
  rowLabel: (r: number) => string;
  colLabel: (c: number) => string;
  describe: (r: number, c: number, v: number) => string;
  highlightCols?: (c: number) => boolean;   // p. ej. tokens de la respuesta
  cell?: number;
  logScale?: boolean;
}

// Escala de color: azul oscuro (poco) → amarillo (mucho). Legible en tema claro y oscuro.
function color(t: number): string {
  const stops = [[13, 8, 135], [126, 3, 168], [204, 71, 120], [248, 149, 64], [240, 249, 33]];
  const x = Math.max(0, Math.min(1, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(x));
  const f = x - i;
  const c = stops[i].map((v, k) => Math.round(v + (stops[i + 1][k] - v) * f));
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

export default function Heatmap({ values, rowLabel, colLabel, describe, highlightCols, cell = 8, logScale }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [hover, setHover] = useState<string | null>(null);
  const rows = values.length;
  const cols = values[0]?.length ?? 0;
  const left = 34;
  const top = 6;

  useEffect(() => {
    const cv = ref.current;
    if (!cv || !rows || !cols) return;
    const ctx = cv.getContext('2d')!;
    const flat = values.flat().map((v) => (logScale ? Math.log1p(Math.max(0, v)) : v));
    const sorted = [...flat].sort((a, b) => a - b);
    // Recorte al percentil 98: unos pocos valores enormes no deben apagar el resto.
    const lo = sorted[0];
    const hi = sorted[Math.floor(sorted.length * 0.98)] || sorted[sorted.length - 1] || 1;
    cv.width = left + cols * cell + 2;
    cv.height = top + rows * cell + 10;
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.font = '9px sans-serif';
    ctx.fillStyle = getComputedStyle(cv).color;
    for (let r = 0; r < rows; r++) {
      if (r % Math.max(1, Math.ceil(rows / 14)) === 0) ctx.fillText(rowLabel(r), 0, top + r * cell + cell - 1);
      for (let c = 0; c < cols; c++) {
        const v = logScale ? Math.log1p(Math.max(0, values[r][c])) : values[r][c];
        ctx.fillStyle = color((v - lo) / (hi - lo || 1));
        ctx.fillRect(left + c * cell, top + r * cell, cell - (cell > 4 ? 1 : 0), cell - (cell > 4 ? 1 : 0));
      }
    }
    if (highlightCols) {
      ctx.fillStyle = '#2bb673';
      for (let c = 0; c < cols; c++) if (highlightCols(c)) ctx.fillRect(left + c * cell, top + rows * cell + 3, cell - 1, 3);
    }
    // Solo se redibuja si cambian los datos: rowLabel/highlightCols son funciones
    // nuevas en cada render y, si estuvieran aquí, cada movimiento del ratón
    // (que cambia el texto de abajo) repintaría decenas de miles de celdas.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [values, rows, cols, cell, logScale]);

  const onMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const scale = e.currentTarget.width / rect.width;
    const c = Math.floor(((e.clientX - rect.left) * scale - left) / cell);
    const r = Math.floor(((e.clientY - rect.top) * scale - top) / cell);
    if (r >= 0 && r < rows && c >= 0 && c < cols) setHover(describe(r, c, values[r][c]));
    else setHover(null);
  };

  return (
    <div>
      <div style={{ overflowX: 'auto' }}>
        <canvas ref={ref} onMouseMove={onMove} onMouseLeave={() => setHover(null)}
          style={{ display: 'block', color: 'var(--mantine-color-dimmed)', maxWidth: 'none' }} />
      </div>
      <Text size="xs" c="dimmed" mih={18} mt={4}>{hover ?? `${colLabel(0)} …`}</Text>
    </div>
  );
}
