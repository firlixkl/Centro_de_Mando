// «Aprendizaje del modelo»: diagnóstico, datos, curva, en qué se fija y dónde falla.
// Todo viene del análisis que el backend guarda al entrenar (core/insights.py).
import {
  Alert, Badge, Group, Paper, Progress, SimpleGrid, Stack, Table, Text, ThemeIcon,
} from '@mantine/core';
import {
  IconAlertTriangle, IconCircleCheck, IconInfoCircle, IconAlertOctagon,
} from '@tabler/icons-react';
import type { Feature, Finding, Model } from '../api';
import { useI18n, type I18nKey } from '../i18n';
import LearningCurve from './LearningCurve';
import { classText } from './MetricsView';

const LEVEL = {
  bad: { color: 'red', icon: IconAlertOctagon },
  warn: { color: 'yellow', icon: IconAlertTriangle },
  info: { color: 'blue', icon: IconInfoCircle },
  ok: { color: 'teal', icon: IconCircleCheck },
} as const;

function Block({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <Paper withBorder p="md" radius="md" bg="var(--mantine-color-body)">
      <Text size="xs" fw={700} tt="uppercase" c="dimmed" mb="sm" style={{ letterSpacing: 0.5 }}>{title}</Text>
      <Stack gap="sm">{children}</Stack>
    </Paper>
  );
}

function Bar({ label, value, max, text }: { label: React.ReactNode; value: number; max: number; text: string }) {
  return (
    <Group gap="xs" wrap="nowrap">
      <Text size="sm" w={230} truncate title={typeof label === 'string' ? label : undefined}>{label}</Text>
      <Progress value={max > 0 ? Math.max(0, (value / max) * 100) : 0} color="blue" size="md" flex={1} />
      <Text size="xs" w={110} ta="right" c="dimmed" style={{ whiteSpace: "nowrap" }}>{text}</Text>
    </Group>
  );
}

export default function ModelInsights({ model }: { model: Model }) {
  const { t } = useI18n();
  const ins = model.insights;
  const names = model.label_names;
  const cls = model.task === 'classification';

  if (!ins) return <Text size="sm" c="dimmed">{t('ins.none')}</Text>;
  if (ins.error) return <Alert color="red" variant="light">{t('ins.failed', { error: ins.error })}</Alert>;

  const score = (v: number) => (cls ? `${(v * 100).toFixed(1)} %` : v.toFixed(3));
  const pct = (v: number) => `${(v * 100).toFixed(1)} %`;

  const findingText = (f: Finding) => {
    const p = { ...f.params };
    for (const k of ['train', 'val', 'baseline']) if (typeof p[k] === 'number') p[k] = score(p[k] as number);
    if (typeof p.cls === 'string') p.cls = classText(p.cls, names);
    return t(`finding.${f.code}` as I18nKey, p);
  };

  const featText = (f: Feature, linear: boolean) => {
    if (f.kind === 'word') return t('ins.word', { column: f.column, value: f.value ?? '' });
    if (f.kind === 'category') return t('ins.category', { column: f.column, value: f.value ?? t('ins.other') });
    return linear ? t('ins.numericHigh', { column: f.column }) : f.column;
  };

  const FeatureList = ({ title, items, linear }: { title: string; items: Feature[]; linear: boolean }) => {
    const max = Math.max(...items.map((i) => Math.abs(i.weight)), 0);
    return (
      <Stack gap={6}>
        <Text size="sm" fw={600}>{title}</Text>
        {items.length === 0 && <Text size="xs" c="dimmed">—</Text>}
        {items.map((f, i) => (
          <Bar key={i} label={featText(f, linear)} value={Math.abs(f.weight)} max={max}
            text={Math.abs(f.weight).toFixed(3)} />
        ))}
      </Stack>
    );
  };

  const { data, baseline, fit, columns, drivers } = ins;
  const maxImp = Math.max(...columns.map((c) => c.importance), 0);
  const linear = drivers?.kind === 'linear';

  return (
    <Stack gap="md">
      <Block title={t('ins.diagnosis')}>
        {ins.findings.map((f, i) => {
          const L = LEVEL[f.level];
          return (
            <Group key={i} gap="sm" wrap="nowrap" align="flex-start">
              <ThemeIcon color={L.color} variant="light" size={28} radius="xl"><L.icon size={16} /></ThemeIcon>
              <Text size="sm" pt={4}>{findingText(f)}</Text>
            </Group>
          );
        })}
      </Block>

      <Block title={t('ins.data')}>
          <SimpleGrid cols={{ base: 1, sm: 3 }} spacing="xs" maw={640}>
            {[
              [t('ins.rowsUsed'), data.rows_used.toLocaleString()],
              [t('ins.rowsDropped'), data.rows_dropped_target.toLocaleString()],
              [t('ins.duplicates'), data.duplicate_rows.toLocaleString()],
            ].map(([k, v]) => (
              <Paper key={k} withBorder p="xs" radius="sm">
                <Text size="xs" c="dimmed">{k}</Text>
                <Text fw={600}>{v}</Text>
              </Paper>
            ))}
          </SimpleGrid>
          {data.classes && (
            <Stack gap={4}>
              <Text size="sm" fw={600}>{t('ins.balance')}</Text>
              {data.classes.slice(0, 10).map((c) => (
                <Bar key={c.class} label={classText(c.class, names)} value={c.share} max={1}
                  text={`${pct(c.share)} · ${c.count.toLocaleString()}`} />
              ))}
            </Stack>
          )}
          {data.target && (
            <Text size="sm">{t('ins.targetStats', {
              mean: data.target.mean, std: data.target.std, min: data.target.min, max: data.target.max,
            })}</Text>
          )}
          {data.text.map((tx) => (
            <Text key={tx.column} size="sm">{t('ins.textStats', {
              column: tx.column, words: tx.avg_words, empty: (tx.empty_share * 100).toFixed(1),
            })}</Text>
          ))}
      </Block>

      <Block title={t('ins.learning')}>
          <Text size="sm">
            {cls
              ? t('ins.baselineCls', {
                cls: classText(baseline.cls ?? '', names),
                base: (baseline.score * 100).toFixed(1),
                val: (fit.val * 100).toFixed(1),
                diff: `${fit.val >= baseline.score ? '+' : ''}${((fit.val - baseline.score) * 100).toFixed(1)}`,
              })
              : t('ins.baselineReg', { mean: baseline.mean ?? 0, mae: baseline.mae ?? 0, val: fit.val.toFixed(3) })}
          </Text>
          <Text size="sm">{t('ins.fitLine', { train: score(fit.train), val: score(fit.val) })}</Text>
          {model.history && (
            <LearningCurve points={model.history.points} xAxis={model.history.x_axis}
              metric={model.history.metric} stoppedEarly={model.history.stopped_early} />
          )}
      </Block>

      <Block title={t('ins.focus')}>
        <Text size="xs" c="dimmed">{t('ins.importanceHint')}</Text>
        {maxImp <= 0
          ? <Text size="sm">{t('ins.importanceNone')}</Text>
          : columns.map((c) => (
            <Bar key={c.column} label={c.column} value={c.importance} max={maxImp}
              text={cls ? `−${(Math.max(c.importance, 0) * 100).toFixed(1)} pt` : `−${Math.max(c.importance, 0).toFixed(3)}`} />
          ))}
        {drivers && (
          <>
            <Text size="xs" c="dimmed" mt="xs">{t(linear ? 'ins.linearHint' : 'ins.treeHint')}</Text>
            <SimpleGrid cols={{ base: 1, md: 2 }} spacing="lg">
              {drivers.groups.flatMap((g, gi) => {
                if (!linear) return [<FeatureList key={gi} title={t('ins.treeUses')} items={g.positive} linear={false} />];
                if (g.other != null) {
                  return [
                    <FeatureList key={`${gi}p`} title={t('ins.toward', { cls: classText(g.class ?? '', names) })} items={g.positive} linear />,
                    <FeatureList key={`${gi}n`} title={t('ins.toward', { cls: classText(g.other, names) })} items={g.negative} linear />,
                  ];
                }
                if (g.class != null) {
                  return [<FeatureList key={gi} title={t('ins.towardClass', { cls: classText(g.class, names) })} items={g.positive} linear />];
                }
                return [
                  <FeatureList key={`${gi}p`} title={t('ins.raise')} items={g.positive} linear />,
                  <FeatureList key={`${gi}n`} title={t('ins.lower')} items={g.negative} linear />,
                ];
              })}
            </SimpleGrid>
          </>
        )}
      </Block>

      <Block title={t('ins.mistakes')}>
        {ins.classes && (
          <Table.ScrollContainer minWidth={500}>
            <Table fz="sm" withTableBorder>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>{t('ins.class')}</Table.Th>
                  <Table.Th>{t('ins.precision')}</Table.Th>
                  <Table.Th>{t('ins.recall')}</Table.Th>
                  <Table.Th>{t('ins.support')}</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {ins.classes.map((c) => (
                  <Table.Tr key={c.class}>
                    <Table.Td fw={500}>{classText(c.class, names)}</Table.Td>
                    <Table.Td>{pct(c.precision)}</Table.Td>
                    <Table.Td>{pct(c.recall)}</Table.Td>
                    <Table.Td>{c.support}</Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </Table.ScrollContainer>
        )}
        <Text size="xs" c="dimmed">{t(cls ? 'ins.errorsCls' : 'ins.errorsReg')}</Text>
        {ins.errors.length === 0 ? <Text size="sm">{t('ins.noErrors')}</Text> : (
          <Table.ScrollContainer minWidth={600}>
            <Table fz="xs" withTableBorder striped>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>{t('ins.inputs')}</Table.Th>
                  <Table.Th>{t('ins.actual')}</Table.Th>
                  <Table.Th>{t('ins.predicted')}</Table.Th>
                  <Table.Th>{cls ? t('ins.confidence') : t('ins.error')}</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {ins.errors.map((e, i) => (
                  <Table.Tr key={i}>
                    <Table.Td maw={520}>
                      <Stack gap={2}>
                        {Object.entries(e.inputs).map(([k, v]) => (
                          <Text key={k} size="xs"><Text span c="dimmed">{k}:</Text> {v === null || v === '' || v === '__missing__' ? '—' : String(v)}</Text>
                        ))}
                      </Stack>
                    </Table.Td>
                    <Table.Td><Badge variant="light" color="gray">{cls ? classText(String(e.actual), names) : e.actual}</Badge></Table.Td>
                    <Table.Td><Badge variant="light" color="red">{cls ? classText(String(e.predicted), names) : e.predicted}</Badge></Table.Td>
                    <Table.Td>{cls ? (e.confidence != null ? pct(e.confidence) : '—') : e.error}</Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </Table.ScrollContainer>
        )}
      </Block>
    </Stack>
  );
}
