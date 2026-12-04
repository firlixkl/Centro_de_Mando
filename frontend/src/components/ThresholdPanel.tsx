// Umbral de decisión (solo clasificación de dos clases): a partir de qué
// probabilidad el modelo dice «sí». Se mueve sin reentrenar: el backend guardó
// las probabilidades del examen y aquí se recalcula todo al instante.
import { useEffect, useMemo, useState } from 'react';
import { Alert, Badge, Button, Group, Paper, Select, SimpleGrid, Slider, Stack, Text } from '@mantine/core';
import { IconDeviceFloppy, IconRotate } from '@tabler/icons-react';
import { api, ApiError, type Model, type ThresholdInfo, type ThresholdPoint } from '../api';
import { useI18n } from '../i18n';
import { notifyError, notifyOk } from '../notify';
import LineChart from './LineChart';
import { ConfusionMatrix, classText, fmtMetric } from './MetricsView';

const ratio = (a: number, b: number) => (b ? a / b : 0);

function scores(p: ThresholdPoint) {
  const n = p.tp + p.fp + p.fn + p.tn;
  const f1pos = ratio(2 * p.tp, 2 * p.tp + p.fp + p.fn);
  const f1neg = ratio(2 * p.tn, 2 * p.tn + p.fn + p.fp);
  return {
    recall: ratio(p.tp, p.tp + p.fn),
    precision: ratio(p.tp, p.tp + p.fp),
    f1_macro: (f1pos + f1neg) / 2,
    accuracy: ratio(p.tp + p.tn, n),
    balanced_accuracy: (ratio(p.tp, p.tp + p.fn) + ratio(p.tn, p.tn + p.fp)) / 2,
  };
}

export default function ThresholdPanel({ model, onSaved }: { model: Model; onSaved: (m: Model) => void }) {
  const { t, errorText } = useI18n();
  const [info, setInfo] = useState<ThresholdInfo | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [value, setValue] = useState(model.threshold?.threshold ?? 0.5);
  const [busy, setBusy] = useState(false);
  const names = model.label_names;

  const load = (positive?: string) =>
    api.threshold(model.id, positive)
      .then(setInfo)
      .catch((e) => setProblem(e instanceof ApiError && e.code === 'threshold_needs_retrain'
        ? t('threshold.needsRetrain') : errorText(e)));

  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { load(model.threshold?.positive); }, [model.id]);

  const at = (v: number) => info?.points[Math.round(v * 100)];
  const point = at(value);
  const base = at(0.5);
  const s = useMemo(() => (point ? scores(point) : null), [point]);

  const curve = useMemo(() => (info?.points ?? []).map((p) => {
    const sc = scores(p);
    return { x: p.t, recall: sc.recall, precision: p.tp + p.fp ? sc.precision : undefined };
  }), [info]);

  if (problem) return <Text size="sm" c="dimmed">{problem}</Text>;
  if (!info || !point || !s || !base) return <Text size="sm" c="dimmed">…</Text>;

  const pos = classText(info.positive, names);
  const neg = classText(info.negative, names);
  const saved = model.threshold;

  const save = async (threshold: number | null) => {
    setBusy(true);
    try {
      const m = await api.setThreshold(model.id, info.positive, threshold);
      onSaved(m);
      if (threshold == null) setValue(0.5);
      notifyOk(t(threshold == null ? 'threshold.reset' : 'threshold.saved'));
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    } finally {
      setBusy(false);
    }
  };

  const pct = (v: number) => `${(v * 100).toFixed(0)} %`;

  return (
    <Stack gap="md">
      <Text size="sm" c="dimmed">{t('threshold.intro')}</Text>
      <Group align="end" gap="lg">
        <Select
          label={t('threshold.positive')}
          w={260}
          value={info.positive}
          allowDeselect={false}
          onChange={(v) => v && load(v)}
          data={[info.positive, info.negative].map((c) => ({ value: c, label: classText(c, names) }))}
        />
        <Stack gap={6} style={{ flex: 1, minWidth: 260 }}>
          <Group justify="space-between">
            <Text size="sm" fw={500}>{t('threshold.value')}: {value.toFixed(2)}</Text>
            {saved && <Badge variant="light">{t('threshold.savedBadge', { v: saved.threshold.toFixed(2) })}</Badge>}
          </Group>
          <Slider value={value} onChange={setValue} min={0} max={1} step={0.01}
            label={(v) => v.toFixed(2)} marks={[{ value: 0.5, label: '0.50' }]} mb="md" />
        </Stack>
      </Group>

      {/* La frase que importa: qué se escapa y cuántas falsas alarmas hay */}
      <Alert variant="light" color="blue" p="sm">
        <Text size="sm">
          {t('threshold.sentence', {
            t: value.toFixed(2), caught: point.tp, total: point.tp + point.fn, missed: point.fn,
            alarms: point.fp, pos, neg,
          })}
        </Text>
        {Math.abs(value - 0.5) > 1e-9 && (
          <Text size="xs" c="dimmed" mt={4}>
            {t('threshold.before', { missed: base.fn, alarms: base.fp })}
          </Text>
        )}
      </Alert>

      <SimpleGrid cols={{ base: 2, sm: 4 }}>
        {([
          ['threshold.recall', s.recall, scores(base).recall],
          ['threshold.precision', s.precision, scores(base).precision],
          ['metrics.f1_macro', s.f1_macro, scores(base).f1_macro],
          ['metrics.accuracy', s.accuracy, scores(base).accuracy],
        ] as const).map(([k, v, b]) => (
          <Paper key={k} withBorder p="sm">
            <Text size="xs" c="dimmed">{t(k, { pos })}</Text>
            <Text fw={600} size="lg">{fmtMetric('accuracy', v)}</Text>
            <Text size="xs" c="dimmed">{t('threshold.at05')}: {fmtMetric('accuracy', b)}</Text>
          </Paper>
        ))}
      </SimpleGrid>

      <SimpleGrid cols={{ base: 1, md: 2 }} spacing="lg">
        <LineChart
          title={t('threshold.chart')}
          xLabel={t('threshold.value')}
          points={curve}
          series={[
            { key: 'recall', label: t('threshold.recallShort') },
            { key: 'precision', label: t('threshold.precisionShort') },
          ]}
          format={pct}
          xFormat={(v) => v.toFixed(2)}
          bounds={[0, 1]}
          marker={value}
        />
        <ConfusionMatrix labelNames={names} cm={{
          labels: [info.negative, info.positive],
          matrix: [[point.tn, point.fp], [point.fn, point.tp]],
        }} />
      </SimpleGrid>
      {info.auc != null && <Text size="xs" c="dimmed">{t('threshold.auc', { auc: info.auc.toFixed(3) })}</Text>}

      <Group>
        <Button leftSection={<IconDeviceFloppy size={16} />} onClick={() => save(value)} loading={busy}>
          {t('threshold.save')}
        </Button>
        {saved && (
          <Button variant="default" leftSection={<IconRotate size={16} />} onClick={() => save(null)} disabled={busy}>
            {t('threshold.resetButton')}
          </Button>
        )}
      </Group>
      <Text size="xs" c="dimmed">{t('threshold.note')}</Text>
    </Stack>
  );
}
