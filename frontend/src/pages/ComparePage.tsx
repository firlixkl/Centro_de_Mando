// Comparar: tabla de métricas lado a lado (mejor valor resaltado), avisos de si
// la comparación es justa, curvas de cada modelo y una prueba común.
import { useEffect, useMemo, useState } from 'react';
import {
  Alert, Badge, Button, Card, Group, MultiSelect, Paper, SimpleGrid, Stack, Table, Text, TextInput, Title,
} from '@mantine/core';
import { IconAlertTriangle, IconCircleCheck, IconTrophy, IconWand } from '@tabler/icons-react';
import {
  api, CLASSIFICATION_METRICS, LOWER_IS_BETTER, REGRESSION_METRICS, defaultMetric, isPercentMetric,
  type Algorithm, type MetricKey, type Model, type Prediction,
} from '../api';
import { useI18n, type I18nKey } from '../i18n';
import { notifyError } from '../notify';
import LearningCurve from '../components/LearningCurve';
import { classText } from '../components/MetricsView';

const METRICS = (task: Model['task'], primary: MetricKey) => {
  const all = task === 'classification' ? CLASSIFICATION_METRICS : REGRESSION_METRICS;
  return [primary, ...all.filter((k) => k !== primary)].map((key) => ({
    key, lowerBetter: LOWER_IS_BETTER.includes(key), pct: isPercentMetric(key),
  }));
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
  // Mismo examen: todos con examen fijo y el mismo porcentaje, o (modelos
  // antiguos) mismo número de filas de examen y misma semilla.
  const allFixed = selected.every((m) => m.metrics.split === 'fixed');
  const sameSplit = allFixed
    ? new Set(selected.map((m) => m.metrics.test_size)).size === 1
    : new Set(selected.map((m) => `${m.metrics.split}|${m.metrics.test_rows}|${seedOf(m)}`)).size === 1;
  // Métrica principal: la que comparten; si no, la de por defecto.
  const primaries = new Set(selected.map((m) => m.metrics.primary ?? (task ? defaultMetric(task) : undefined)));
  const primary: MetricKey | null = task ? (primaries.size === 1 ? [...primaries][0]! : defaultMetric(task)) : null;
  const withCv = selected.some((m) => m.metrics.cv);
  const featureCols = [...new Set(selected.flatMap((m) => Object.keys(m.features)))];

  const cvOf = (m: Model, key: MetricKey) => m.metrics.cv?.metrics[key];
  const bestCv = (key: MetricKey, lowerBetter: boolean) => {
    const vals = selected.map((m) => cvOf(m, key)?.mean).filter((v): v is number => v != null);
    return lowerBetter ? Math.min(...vals) : Math.max(...vals);
  };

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
                  {task && primary && withCv && (() => {
                    const lb = LOWER_IS_BETTER.includes(primary);
                    const b = bestCv(primary, lb);
                    return (
                      <Table.Tr>
                        <Table.Td>
                          <Text size="sm" fw={500}>{t('compare.cvRow', { metric: t(`metrics.${primary}` as I18nKey) })}</Text>
                          <Text size="xs" c="dimmed">{t('compare.cvRowHint')}</Text>
                        </Table.Td>
                        {selected.map((m) => {
                          const c = cvOf(m, primary);
                          const isBest = c != null && c.mean === b;
                          const f = (v: number) => fmtMetric(v, isPercentMetric(primary));
                          return (
                            <Table.Td key={m.id}>
                              {c ? (
                                <Group gap={6} wrap="nowrap">
                                  <Text size="sm" fw={isBest ? 700 : 400} c={isBest ? 'teal' : undefined}>
                                    {f(c.mean)} <Text span size="xs" c="dimmed">± {f(c.std)}</Text>
                                  </Text>
                                  {isBest && <IconTrophy size={14} color="var(--mantine-color-teal-5)" />}
                                </Group>
                              ) : <Text size="sm" c="dimmed">{t('compare.noCv')}</Text>}
                            </Table.Td>
                          );
                        })}
                      </Table.Tr>
                    );
                  })()}
                  {task && primary && METRICS(task, primary).map(({ key, lowerBetter, pct }) => {
                    const b = best(key, lowerBetter);
                    return (
                      <Table.Tr key={key}>
                        <Table.Td>
                          <Group gap={6}>
                            <Text size="sm" fw={500}>{t(`metrics.${key}` as I18nKey)}</Text>
                            {key === primary && <Badge size="xs" variant="light">{t('metrics.primary')}</Badge>}
                          </Group>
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
                    { label: t('compare.exam'), get: (m: Model) => t(m.metrics.split === 'fixed' ? 'metrics.splitFixed' : 'metrics.splitRandom') },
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
