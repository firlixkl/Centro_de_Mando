// Grupos: reúne modelos que persiguen un mismo objetivo (p. ej. «detector v1»),
// los ordena por una métrica y muestra cómo ha ido mejorando con cada intento.
import { useEffect, useMemo, useState } from 'react';
import {
  ActionIcon, Badge, Button, Card, Group, Modal, MultiSelect, Paper, Select, SimpleGrid, Stack, Table,
  Text, TextInput, Textarea, Title, Tooltip, UnstyledButton,
} from '@mantine/core';
import { IconEdit, IconPlus, IconScale, IconTrash, IconTrophy, IconX } from '@tabler/icons-react';
import {
  api, CLASSIFICATION_METRICS, LOWER_IS_BETTER, REGRESSION_METRICS, defaultMetric, isPercentMetric,
  type Algorithm, type Group as ModelGroup, type MetricKey, type Model,
} from '../api';
import { useI18n, type I18nKey } from '../i18n';
import { notifyError, notifyOk } from '../notify';
import LineChart from '../components/LineChart';
import { fmtMetric } from '../components/MetricsView';

interface Draft { id?: number; name: string; goal: string; metric: MetricKey | null }

export default function GroupsPage({ onCompare }: { onCompare: (ids: number[]) => void }) {
  const { t, loc, errorText } = useI18n();
  const [groups, setGroups] = useState<ModelGroup[]>([]);
  const [models, setModels] = useState<Model[]>([]);
  const [algorithms, setAlgorithms] = useState<Algorithm[]>([]);
  const [current, setCurrent] = useState<number | null>(null);
  const [draft, setDraft] = useState<Draft | null>(null);
  const [toAdd, setToAdd] = useState<string[]>([]);

  const load = () =>
    Promise.all([api.groups(), api.models(), api.algorithms()])
      .then(([g, m, a]) => {
        setGroups(g);
        setModels(m);
        setAlgorithms(a);
        setCurrent((c) => (g.some((x) => x.id === c) ? c : g[0]?.id ?? null));
      })
      .catch((e) => notifyError(t('common.error'), errorText(e)));

  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { load(); }, []);

  const group = groups.find((g) => g.id === current) ?? null;
  const members = useMemo(
    () => (group?.model_ids ?? []).map((id) => models.find((m) => m.id === id)).filter((m): m is Model => !!m),
    [group, models],
  );
  const algoLabel = (key: string) => loc(algorithms.find((a) => a.key === key)?.label) || key;

  // Métrica del grupo: la elegida, o la principal del primer modelo.
  const metric: MetricKey = group?.metric
    ?? members[0]?.metrics.primary ?? (members[0] ? defaultMetric(members[0].task) : 'f1_macro');
  const lower = LOWER_IS_BETTER.includes(metric);
  const value = (m: Model) => m.metrics[metric] as number | undefined;
  const better = (a: number, b: number) => (lower ? a < b : a > b);

  const ranked = [...members].sort((a, b) => {
    const va = value(a); const vb = value(b);
    if (va == null) return 1;
    if (vb == null) return -1;
    return lower ? va - vb : vb - va;
  });

  // Historial: cada entrenamiento en orden de fecha y el mejor hasta ese momento.
  const history = useMemo(() => {
    let bestSoFar: number | undefined;
    return [...members]
      .sort((a, b) => a.created_at.localeCompare(b.created_at))
      .filter((m) => value(m) != null)
      .map((m, i) => {
        const v = value(m)!;
        if (bestSoFar == null || better(v, bestSoFar)) bestSoFar = v;
        return { x: i + 1, value: v, best: bestSoFar };
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [members, metric]);

  const save = async () => {
    if (!draft) return;
    try {
      const g = draft.id
        ? await api.updateGroup(draft.id, draft.name, draft.goal, draft.metric)
        : await api.createGroup(draft.name, draft.goal, draft.metric);
      setDraft(null);
      await load();
      setCurrent(g.id);
      notifyOk(t('groups.saved'));
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    }
  };

  const remove = async () => {
    if (!group || !window.confirm(t('groups.confirmDelete'))) return;
    try {
      await api.deleteGroup(group.id);
      setCurrent(null);
      await load();
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    }
  };

  const change = async (fn: () => Promise<ModelGroup>) => {
    try {
      const g = await fn();
      setGroups((list) => list.map((x) => (x.id === g.id ? g : x)));
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    }
  };

  const metricOptions = [
    { group: t('train.classification'), items: CLASSIFICATION_METRICS.map((m) => ({ value: m, label: t(`metrics.${m}` as I18nKey) })) },
    { group: t('train.regression'), items: REGRESSION_METRICS.map((m) => ({ value: m, label: t(`metrics.${m}` as I18nKey) })) },
  ];
  const fmt = (v: number | undefined) => fmtMetric(metric, v);
  const top = ranked[0];

  return (
    <Stack maw={1200}>
      <Group justify="space-between">
        <Text size="sm" c="dimmed" maw={700}>{t('groups.intro')}</Text>
        <Button leftSection={<IconPlus size={16} />} onClick={() => setDraft({ name: '', goal: '', metric: null })}>
          {t('groups.new')}
        </Button>
      </Group>

      {groups.length === 0 && <Text c="dimmed">{t('groups.none')}</Text>}

      {groups.length > 0 && (
        <Group align="flex-start" gap="md" wrap="nowrap">
          {/* Lista de grupos */}
          <Stack gap="xs" w={260} style={{ flexShrink: 0 }}>
            {groups.map((g) => (
              <UnstyledButton key={g.id} onClick={() => setCurrent(g.id)}>
                <Paper withBorder p="sm" radius="md"
                  bg={g.id === current ? 'var(--mantine-color-default-hover)' : undefined}
                  style={g.id === current ? { borderColor: 'var(--mantine-color-blue-filled)' } : undefined}>
                  <Text fw={600} size="sm" truncate>{g.name}</Text>
                  {g.goal && <Text size="xs" c="dimmed" lineClamp={2}>{g.goal}</Text>}
                  <Text size="xs" c="dimmed" mt={4}>{t('groups.count', { n: g.model_ids.length })}</Text>
                </Paper>
              </UnstyledButton>
            ))}
          </Stack>

          {/* Detalle del grupo elegido */}
          {group && (
            <Stack gap="md" style={{ flex: 1, minWidth: 0 }}>
              <Card withBorder>
                <Group justify="space-between" align="flex-start" wrap="nowrap">
                  <Stack gap={4} style={{ minWidth: 0 }}>
                    <Title order={4}>{group.name}</Title>
                    {group.goal && <Text size="sm" c="dimmed">{group.goal}</Text>}
                    <Group gap={6}>
                      <Badge variant="light">{t('groups.rankedBy', { metric: t(`metrics.${metric}` as I18nKey) })}</Badge>
                      {lower && <Badge variant="light" color="gray">{t('compare.lowerBetter')}</Badge>}
                    </Group>
                  </Stack>
                  <Group gap={4} wrap="nowrap">
                    <Tooltip label={t('groups.compare')}>
                      <ActionIcon variant="subtle" disabled={ranked.length < 2} aria-label={t('groups.compare')}
                        onClick={() => onCompare(ranked.slice(0, 6).map((m) => m.id))}>
                        <IconScale size={16} />
                      </ActionIcon>
                    </Tooltip>
                    <Tooltip label={t('groups.edit')}>
                      <ActionIcon variant="subtle" aria-label={t('groups.edit')}
                        onClick={() => setDraft({ id: group.id, name: group.name, goal: group.goal, metric: group.metric })}>
                        <IconEdit size={16} />
                      </ActionIcon>
                    </Tooltip>
                    <Tooltip label={t('common.delete')}>
                      <ActionIcon variant="subtle" color="red" onClick={remove} aria-label={t('common.delete')}>
                        <IconTrash size={16} />
                      </ActionIcon>
                    </Tooltip>
                  </Group>
                </Group>
              </Card>

              {members.length === 0 && <Text size="sm" c="dimmed">{t('groups.empty')}</Text>}

              {top && value(top) != null && (
                <SimpleGrid cols={{ base: 1, sm: 3 }}>
                  <Paper withBorder p="sm">
                    <Text size="xs" c="dimmed">{t('groups.best')}</Text>
                    <Text fw={700} size="xl">{fmt(value(top))}</Text>
                    <Text size="xs" truncate>{top.name}</Text>
                  </Paper>
                  <Paper withBorder p="sm">
                    <Text size="xs" c="dimmed">{t('groups.trainings')}</Text>
                    <Text fw={700} size="xl">{members.length}</Text>
                  </Paper>
                  <Paper withBorder p="sm">
                    <Text size="xs" c="dimmed">{t('groups.firstToBest')}</Text>
                    <Text fw={700} size="xl">
                      {history.length > 1
                        ? `${fmt(history[0].value)} → ${fmt(history[history.length - 1].best)}`
                        : '–'}
                    </Text>
                  </Paper>
                </SimpleGrid>
              )}

              {history.length > 1 && (
                <Card withBorder>
                  <LineChart
                    title={t('groups.history', { metric: t(`metrics.${metric}` as I18nKey) })}
                    xLabel={t('groups.attempt')}
                    points={history}
                    series={[
                      { key: 'value', label: t('groups.eachTraining') },
                      { key: 'best', label: t('groups.bestSoFar') },
                    ]}
                    format={(v) => (isPercentMetric(metric) ? `${(v * 100).toFixed(0)} %` : v.toFixed(2))}
                    bounds={isPercentMetric(metric) ? [0, 1] : undefined}
                  />
                </Card>
              )}

              {ranked.length > 0 && (
                <Card withBorder>
                  <Table.ScrollContainer minWidth={600}>
                    <Table verticalSpacing="xs" fz="sm" highlightOnHover>
                      <Table.Thead>
                        <Table.Tr>
                          <Table.Th w={40}>#</Table.Th>
                          <Table.Th>{t('groups.model')}</Table.Th>
                          <Table.Th>{t('models.dataset')}</Table.Th>
                          <Table.Th ta="right">{t(`metrics.${metric}` as I18nKey)}</Table.Th>
                          <Table.Th ta="right">{t('metrics.cvShort')}</Table.Th>
                          <Table.Th>{t('models.created')}</Table.Th>
                          <Table.Th w={40} />
                        </Table.Tr>
                      </Table.Thead>
                      <Table.Tbody>
                        {ranked.map((m, i) => {
                          const cv = m.metrics.cv?.metrics[metric];
                          return (
                            <Table.Tr key={m.id}>
                              <Table.Td>{i === 0 && value(m) != null ? <IconTrophy size={16} color="var(--mantine-color-teal-5)" /> : i + 1}</Table.Td>
                              <Table.Td>
                                <Text size="sm" fw={500}>{m.name}</Text>
                                <Text size="xs" c="dimmed">{algoLabel(m.algorithm)}</Text>
                              </Table.Td>
                              <Table.Td><Text size="xs" c="dimmed">{m.dataset_name ?? '—'} → {m.target}</Text></Table.Td>
                              <Table.Td ta="right" fw={700} c={i === 0 ? 'teal' : undefined}>{fmt(value(m))}</Table.Td>
                              <Table.Td ta="right" c="dimmed">{cv ? `${fmt(cv.mean)} ± ${isPercentMetric(metric) ? (cv.std * 100).toFixed(1) : cv.std.toFixed(3)}` : '–'}</Table.Td>
                              <Table.Td><Text size="xs" c="dimmed">{new Date(m.created_at).toLocaleString()}</Text></Table.Td>
                              <Table.Td>
                                <Tooltip label={t('groups.remove')}>
                                  <ActionIcon variant="subtle" color="gray" aria-label={t('groups.remove')}
                                    onClick={() => change(() => api.removeFromGroup(group.id, m.id))}>
                                    <IconX size={14} />
                                  </ActionIcon>
                                </Tooltip>
                              </Table.Td>
                            </Table.Tr>
                          );
                        })}
                      </Table.Tbody>
                    </Table>
                  </Table.ScrollContainer>
                </Card>
              )}

              <Card withBorder>
                <Group align="end">
                  <MultiSelect
                    label={t('groups.add')}
                    placeholder={t('groups.addPlaceholder')}
                    style={{ flex: 1 }}
                    searchable
                    value={toAdd}
                    onChange={setToAdd}
                    data={models.filter((m) => !group.model_ids.includes(m.id)).map((m) => ({
                      value: String(m.id), label: `#${m.id} ${m.name} · ${algoLabel(m.algorithm)}`,
                    }))}
                  />
                  <Button variant="light" disabled={toAdd.length === 0}
                    onClick={() => change(() => api.addToGroup(group.id, toAdd.map(Number))).then(() => setToAdd([]))}>
                    {t('groups.addButton')}
                  </Button>
                </Group>
                <Text size="xs" c="dimmed" mt={6}>{t('groups.addHint')}</Text>
              </Card>
            </Stack>
          )}
        </Group>
      )}

      <Modal opened={draft != null} onClose={() => setDraft(null)} title={draft?.id ? t('groups.edit') : t('groups.new')}>
        {draft && (
          <Stack>
            <TextInput label={t('groups.name')} placeholder={t('groups.namePlaceholder')} value={draft.name} data-autofocus
              onChange={(e) => { const v = e.currentTarget.value; setDraft((d) => d && { ...d, name: v }); }} />
            <Textarea label={t('groups.goal')} placeholder={t('groups.goalPlaceholder')} autosize minRows={2} value={draft.goal}
              onChange={(e) => { const v = e.currentTarget.value; setDraft((d) => d && { ...d, goal: v }); }} />
            <Select label={t('groups.metric')} description={t('groups.metricHint')} clearable
              placeholder={t('groups.metricAuto')} data={metricOptions} value={draft.metric}
              onChange={(v) => setDraft((d) => d && { ...d, metric: v as MetricKey | null })} />
            <Group justify="flex-end">
              <Button variant="default" onClick={() => setDraft(null)}>{t('common.cancel')}</Button>
              <Button onClick={save} disabled={!draft.name.trim()}>{t('common.save')}</Button>
            </Group>
          </Stack>
        )}
      </Modal>
    </Stack>
  );
}
