// Curva de aprendizaje: métrica (y pérdida, si el modelo la tiene) por paso.
import { SimpleGrid, Stack, Text } from '@mantine/core';
import type { CurvePoint, History } from '../api';
import { useI18n, type I18nKey } from '../i18n';
import LineChart from './LineChart';

interface Props {
  points: CurvePoint[];
  xAxis: History['x_axis'] | null;
  metric: History['metric'];
  stoppedEarly?: number;
  /** Solo la métrica principal, sin pérdida ni explicación (para comparar). */
  compact?: boolean;
}

export default function LearningCurve({ points, xAxis, metric, stoppedEarly, compact }: Props) {
  const { t } = useI18n();
  const series = [
    { key: 'train', label: t('curve.train') },
    { key: 'val', label: t('curve.val') },
  ];
  const score = points.map((p) => ({ x: p.x, train: p.train_score, val: p.val_score }));
  const hasLoss = !compact && points.some((p) => p.val_loss != null);
  const loss = points.map((p) => ({ x: p.x, train: p.train_loss, val: p.val_loss }));
  const xLabel = t(`curve.x.${xAxis ?? 'rows'}` as I18nKey);
  const pct = metric === 'accuracy';

  return (
    <Stack gap="xs">
      <SimpleGrid cols={{ base: 1, md: hasLoss ? 2 : 1 }}>
        <LineChart
          title={t(`metrics.${metric}` as I18nKey)}
          xLabel={xLabel}
          points={score}
          series={series}
          format={(v) => (pct ? `${(v * 100).toFixed(1)} %` : v.toFixed(3))}
          bounds={pct ? [0, 1] : [-Infinity, 1]}
        />
        {hasLoss && (
          <LineChart title={t('curve.loss')} xLabel={xLabel} points={loss} series={series} />
        )}
      </SimpleGrid>
      {!compact && <Text size="xs" c="dimmed">
        {t(`curve.hint.${xAxis ?? 'rows'}` as I18nKey)}
        {stoppedEarly ? ` ${t('curve.stoppedEarly', { epoch: stoppedEarly })}` : ''}
      </Text>}
    </Stack>
  );
}
