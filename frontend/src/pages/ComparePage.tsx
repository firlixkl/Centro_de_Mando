// Comparar: tabla de métricas lado a lado (mejor valor resaltado), avisos de si
// la comparación es justa, curvas de cada modelo y una prueba común.
import { useEffect, useMemo, useState } from 'react';
import {
  Alert, Badge, Button, Card, Group, MultiSelect, Paper, SimpleGrid, Stack, Table, Text, TextInput, Title,
} from '@mantine/core';
import { IconAlertTriangle, IconCircleCheck, IconTrophy, IconWand } from '@tabler/icons-react';
import { api, type Algorithm, type Metrics, type Model, type Prediction } from '../api';
import { useI18n, type I18nKey } from '../i18n';
import { notifyError } from '../notify';
import LearningCurve from '../components/LearningCurve';
import { classText } from '../components/MetricsView';

type MetricKey = keyof Metrics;
const METRICS: Record<Model['task'], { key: MetricKey; lowerBetter?: boolean; pct?: boolean }[]> = {
  classification: [
    { key: 'accuracy', pct: true }, { key: 'f1_macro', pct: true },
    { key: 'precision_macro', pct: true }, { key: 'recall_macro', pct: true },
  ],
  regression: [{ key: 'r2' }, { key: 'mae', lowerBetter: true }, { key: 'rmse', lowerBetter: true }],
};

const seedOf = (m: Model) => (m.advanced?.general?.random_state as number | undefined) ?? 42;

export default function ComparePage() {
  const { t, loc, errorText } = useI18n();
  const [models, setModels] = useState<Model[]>([]);
  const [algorithms, setAlgorithms] = useState<Algorithm[]>([]);
  const [ids, setIds] = useState<string[]>(() => JSON.parse(localStorage.getItem('compare') ?? '[]'));
  const [input, setInput] = useState<Record<string, string>>({});
  const [preds, setPreds] = useState<Record<number, Prediction | string>>({});
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    Promise.all([api.models(), api.algorithms()])
      .then(([m, a]) => {
        setModels(m);
        setAlgorithms(a);
        setIds((cur) => cur.filter((id) => m.some((x) => String(x.id) === id)));
      })
      .catch((e) => notifyError(t('common.error'), errorText(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const choose = (v: string[]) => {
    localStorage.setItem('compare', JSON.stringify(v));
    setIds(v);
    setPreds({});
  };

  const selected = useMemo(
    () => ids.map((id) => models.find((m) => String(m.id) === id)).filter((m): m is Model => !!m),
    [ids, models],
  );
  const algoLabel = (key: string) => loc(algorithms.find((a) => a.key === key)?.label) || key;

  if (models.length < 2) return <Text c="dimmed">{t('compare.empty')}</Text>;

  const tasks = new Set(selected.map((m) => m.task));
  const task = tasks.size === 1 ? selected[0]?.task : null;
  const sameData = new Set(selected.map((m) => `${m.dataset_id}|${m.target}`)).size === 1;
  const sameSplit = new Set(selected.map((m) => `${m.metrics.test_rows}|${seedOf(m)}`)).size === 1;
  const featureCols = [...new Set(selected.flatMap((m) => Object.keys(m.features)))];

  const best = (key: MetricKey, lowerBetter?: boolean) => {
    const vals = selected.map((m) => m.metrics[key] as number | undefined).filter((v): v is number => v != null);
    return lowerBetter ? Math.min(...vals) : Math.max(...vals);
  };

  const fmtMetric = (v: number | undefined, pct?: boolean) =>
    v == null ? '—' : pct ? `${(v * 100).toFixed(1)} %` : v.toFixed(3);

  const tryAll = async () => {
    setBusy(true);
    const out: Record<number, Prediction | string> = {};
    await Promise.all(selected.map(async (m) => {
      const row = Object.fromEntries(Object.keys(m.features).map((c) => [c, input[c] ?? '']));
      try {
        out[m.id] = (await api.predict(m.id, [row])).results[0];
      } catch (e) {
        out[m.id] = errorText(e);
      }
    }));
    setPreds(out);
    setBusy(false);
  };

  const predText = (m: Model, p: Prediction | string | undefined) => {
    if (p === undefined) return '—';
    if (typeof p === 'string') return p;
    if (typeof p.prediction === 'number') return String(Number(p.prediction.toFixed(4)));
    const top = p.probabilities?.[String(p.prediction)];
    return `${classText(String(p.prediction), m.label_names)}${top != null ? ` · ${(top * 100).toFixed(1)} %` : ''}`;
  };

  return (
    <Stack maw={1200}>
      <Card withBorder>
        <Stack gap="xs">
          <MultiSelect
            label={t('compare.pick')}
            description={t('compare.pickHint')}
            data={models.map((m) => ({
              value: String(m.id),
              label: `#${m.id} ${m.name} · ${algoLabel(m.algorithm)}`,
            }))}
            value={ids}
            onChange={choose}
            searchable
            clearable
            maxValues={6}
          />
        </Stack>
      </Card>

      {selected.length >= 2 && (
        <>
          {tasks.size > 1 && (
            <Alert color="red" variant="light" icon={<IconAlertTriangle size={18} />}>{t('compare.mixedTasks')}</Alert>
          )}
          {tasks.size === 1 && !sameData && (
            <Alert color="yellow" variant="light" icon={<IconAlertTriangle size={18} />}>{t('compare.differentData')}</Alert>
          )}
          {tasks.size === 1 && sameData && !sameSplit && (
            <Alert color="yellow" variant="light" icon={<IconAlertTriangle size={18} />}>{t('compare.differentSplit')}</Alert>
          )}
          {tasks.size === 1 && sameData && sameSplit && (
            <Alert color="teal" variant="light" icon={<IconCircleCheck size={18} />}>{t('compare.sameSplit')}</Alert>
          )}

          <Card withBorder>
            <Table.ScrollContainer minWidth={600}>
              <Table withColumnBorders verticalSpacing="sm" fz="sm">
                <Table.Thead>
                  <Table.Tr>
                    <Table.Th w={200}>{t('compare.metric')}</Table.Th>
                    {selected.map((m) => (
                      <Table.Th key={m.id}>
                        <Text size="sm" fw={600} lineClamp={2}>{m.name}</Text>
                        <Badge size="xs" variant="light" mt={4}>{algoLabel(m.algorithm)}</Badge>
                      </Table.Th>
                    ))}
                  </Table.Tr>
                </Table.Thead>
                <Table.Tbody>
                  {task && METRICS[task].map(({ key, lowerBetter, pct }) => {
                    const b = best(key, lowerBetter);
                    return (
                      <Table.Tr key={key}>
                        <Table.Td>
                          <Text size="sm" fw={500}>{t(`metrics.${key}` as I18nKey)}</Text>
                          {lowerBetter && <Text size="xs" c="dimmed">{t('compare.lowerBetter')}</Text>}
                        </Table.Td>
                        {selected.map((m) => {
                          const v = m.metrics[key] as number | undefined;
                          const isBest = v != null && v === b;
                          return (
                            <Table.Td key={m.id}>
                              <Group gap={6} wrap="nowrap">
                                <Text size="sm" fw={isBest ? 700 : 400} c={isBest ? 'teal' : undefined}>{fmtMetric(v, pct)}</Text>
                                {isBest && <IconTrophy size={14} color="var(--mantine-color-teal-5)" aria-label={t('compare.best')} />}
                              </Group>
                            </Table.Td>
                          );
                        })}
                      </Table.Tr>
                    );
                  })}
                  {[
                    { label: t('compare.trainRows'), get: (m: Model) => m.metrics.train_rows.toLocaleString() },
                    { label: t('compare.testRows'), get: (m: Model) => m.metrics.test_rows.toLocaleString() },
                    { label: t('compare.time'), get: (m: Model) => `${m.metrics.fit_seconds} s` },
                    { label: t('models.dataset'), get: (m: Model) => `${m.dataset_name ?? '—'} → ${m.target}` },
                    { label: t('compare.columns'), get: (m: Model) => Object.keys(m.features).join(', ') },
                  ].map((row) => (
                    <Table.Tr key={row.label}>
                      <Table.Td><Text size="sm" c="dimmed">{row.label}</Text></Table.Td>
                      {selected.map((m) => <Table.Td key={m.id}><Text size="sm" c="dimmed">{row.get(m)}</Text></Table.Td>)}
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
            </Table.ScrollContainer>
          </Card>

          <Card withBorder>
            <Stack gap="sm">
              <Title order={5}>{t('compare.tryAll')}</Title>
              <Text size="sm" c="dimmed">{t('compare.tryAllHint')}</Text>
              <SimpleGrid cols={{ base: 1, sm: 2, lg: 3 }}>
                {featureCols.map((c) => (
                  <TextInput key={c} label={c} value={input[c] ?? ''}
                    onChange={(e) => {
                      const v = e.currentTarget.value;
                      setInput((s) => ({ ...s, [c]: v }));
                    }} />
                ))}
              </SimpleGrid>
              <Group>
                <Button leftSection={<IconWand size={16} />} onClick={tryAll} loading={busy}>{t('models.predict')}</Button>
              </Group>
              {Object.keys(preds).length > 0 && (
                <SimpleGrid cols={{ base: 1, sm: 2, lg: Math.min(selected.length, 4) }}>
                  {selected.map((m) => (
                    <Paper key={m.id} withBorder p="sm" radius="md">
                      <Text size="xs" c="dimmed" lineClamp={1}>{m.name}</Text>
                      <Text fw={700} c="teal">{predText(m, preds[m.id])}</Text>
                    </Paper>
                  ))}
                </SimpleGrid>
              )}
            </Stack>
          </Card>

          {selected.some((m) => m.history) && (
            <Card withBorder>
              <Stack gap="sm">
                <Title order={5}>{t('compare.curves')}</Title>
                <SimpleGrid cols={{ base: 1, lg: 2 }} spacing="lg">
                  {selected.filter((m) => m.history).map((m) => (
                    <Stack key={m.id} gap={4}>
                      <Text size="sm" fw={600}>{m.name} <Text span size="xs" c="dimmed">· {algoLabel(m.algorithm)}</Text></Text>
                      <LearningCurve points={m.history!.points} xAxis={m.history!.x_axis}
                        metric={m.history!.metric} stoppedEarly={m.history!.stopped_early} compact />
                    </Stack>
                  ))}
                </SimpleGrid>
              </Stack>
            </Card>
          )}
        </>
      )}
    </Stack>
  );
}
