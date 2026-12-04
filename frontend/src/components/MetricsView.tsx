// Muestra las métricas de un modelo (clasificación o regresión).
// La métrica principal va primero y marcada; si hubo validación cruzada,
// debajo de cada cifra aparece su media ± desviación en las particiones.
import { Badge, Group, Paper, SimpleGrid, Stack, Table, Text } from '@mantine/core';
import {
  CLASSIFICATION_METRICS, REGRESSION_METRICS, defaultMetric, isPercentMetric,
  type MetricKey, type Metrics, type Task,
} from '../api';
import { useI18n, type I18nKey } from '../i18n';

/** Muestra "ataque (1)" si la clase "1" tiene nombre; si no, solo "1". */
export const classText = (c: string, names?: Record<string, string>) => (names?.[c] ? `${names[c]} (${c})` : c);

export const fmtMetric = (k: MetricKey, v: number | undefined | null) =>
  v == null || Number.isNaN(v) ? '–' : isPercentMetric(k) ? `${(v * 100).toFixed(1)} %` : v.toFixed(3);

const fmtStd = (k: MetricKey, v: number) => (isPercentMetric(k) ? `${(v * 100).toFixed(1)}` : v.toFixed(3));

/** Las métricas de una tarea, con la principal delante. */
export const metricOrder = (task: Task, primary?: MetricKey): MetricKey[] => {
  const all = task === 'classification' ? CLASSIFICATION_METRICS : REGRESSION_METRICS;
  const p = primary && all.includes(primary) ? primary : defaultMetric(task);
  return [p, ...all.filter((k) => k !== p)];
};

interface Props {
  task: Task;
  metrics: Metrics;
  labelNames?: Record<string, string>;
  /** Sin la línea de filas/tiempo (p. ej. al evaluar con otro dataset). */
  compact?: boolean;
}

export function ConfusionMatrix({ cm, labelNames }: { cm: NonNullable<Metrics['confusion_matrix']>; labelNames?: Record<string, string> }) {
  const { t } = useI18n();
  if (cm.labels.length > 20) return null;
  return (
    <Stack gap={4}>
      <Text size="sm">{t('metrics.confusion')}</Text>
      <Group>
        <Table withTableBorder withColumnBorders fz="xs" w="auto">
          <Table.Thead>
            <Table.Tr>
              <Table.Th />
              {cm.labels.map((l) => <Table.Th key={l}>{classText(l, labelNames)}</Table.Th>)}
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {cm.matrix.map((row, i) => (
              <Table.Tr key={cm.labels[i]}>
                <Table.Th>{classText(cm.labels[i], labelNames)}</Table.Th>
                {row.map((n, j) => (
                  <Table.Td key={j} fw={i === j ? 700 : undefined} c={i === j ? 'teal' : undefined}>{n}</Table.Td>
                ))}
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
      </Group>
    </Stack>
  );
}

export default function MetricsView({ task, metrics, labelNames, compact }: Props) {
  const { t } = useI18n();
  const primary = metrics.primary ?? defaultMetric(task);
  const keys = metricOrder(task, primary).filter((k) => metrics[k] != null);
  const cv = metrics.cv;

  return (
    <Stack gap="sm">
      <SimpleGrid cols={{ base: 2, sm: keys.length > 4 ? 5 : keys.length }}>
        {keys.map((k) => {
          const isPrimary = k === primary;
          const c = cv?.metrics[k];
          return (
            <Paper key={k} withBorder p="sm"
              style={isPrimary ? { borderColor: 'var(--mantine-color-blue-filled)' } : undefined}>
              <Group gap={6} justify="space-between" wrap="nowrap">
                <Text size="xs" c="dimmed" truncate>{t(`metrics.${k}` as I18nKey)}</Text>
                {isPrimary && <Badge size="xs" variant="light">{t('metrics.primary')}</Badge>}
              </Group>
              <Text fw={600} size="lg">{fmtMetric(k, metrics[k] as number)}</Text>
              {c && (
                <Text size="xs" c="dimmed">
                  {t('metrics.cvShort')}: {fmtMetric(k, c.mean)} ± {fmtStd(k, c.std)}
                </Text>
              )}
            </Paper>
          );
        })}
      </SimpleGrid>
      {!compact && (
        <Text size="xs" c="dimmed">
          {t('metrics.split', { train: metrics.train_rows, test: metrics.test_rows, secs: metrics.fit_seconds })}
          {' · '}
          {t(metrics.split === 'fixed' ? 'metrics.splitFixed' : 'metrics.splitRandom')}
          {cv && <> · {t('metrics.cvFolds', { n: cv.folds })}</>}
        </Text>
      )}
      {metrics.confusion_matrix && <ConfusionMatrix cm={metrics.confusion_matrix} labelNames={labelNames} />}
    </Stack>
  );
}
