// Muestra las métricas de un modelo (clasificación o regresión).
import { Group, Paper, SimpleGrid, Stack, Table, Text } from '@mantine/core';
import type { Metrics, Task } from '../api';
import { useI18n, type I18nKey } from '../i18n';

const KEYS: Record<Task, (keyof Metrics)[]> = {
  classification: ['accuracy', 'f1_macro', 'precision_macro', 'recall_macro'],
  regression: ['r2', 'mae', 'rmse'],
};
const PERCENT = new Set<keyof Metrics>(['accuracy', 'f1_macro', 'precision_macro', 'recall_macro']);

/** Muestra "ataque (1)" si la clase "1" tiene nombre; si no, solo "1". */
export const classText = (c: string, names?: Record<string, string>) => (names?.[c] ? `${names[c]} (${c})` : c);

interface Props {
  task: Task;
  metrics: Metrics;
  labelNames?: Record<string, string>;
}

export default function MetricsView({ task, metrics, labelNames }: Props) {
  const { t } = useI18n();
  const cm = metrics.confusion_matrix;
  const fmt = (k: keyof Metrics) => {
    const v = metrics[k] as number;
    return PERCENT.has(k) ? `${(v * 100).toFixed(1)} %` : v.toFixed(3);
  };

  return (
    <Stack gap="sm">
      <SimpleGrid cols={{ base: 2, sm: 4 }}>
        {KEYS[task].map((k) => (
          <Paper key={k} withBorder p="sm">
            <Text size="xs" c="dimmed">{t(`metrics.${k}` as I18nKey)}</Text>
            <Text fw={600} size="lg">{fmt(k)}</Text>
          </Paper>
        ))}
      </SimpleGrid>
      <Text size="xs" c="dimmed">
        {t('metrics.split', { train: metrics.train_rows, test: metrics.test_rows, secs: metrics.fit_seconds })}
      </Text>
      {cm && cm.labels.length <= 20 && (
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
      )}
    </Stack>
  );
}
