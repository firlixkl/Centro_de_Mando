// «Limpiar datos»: muestra los problemas del dataset y deja elegir qué arreglar.
// Siempre se puede ver una vista previa antes de aplicar, y por defecto se crea
// un dataset nuevo, así el original no se toca.
import { useEffect, useMemo, useState } from 'react';
import {
  Alert, Badge, Button, Checkbox, Drawer, Group, Paper, Radio, ScrollArea, SegmentedControl, Select,
  SimpleGrid, Stack, Table, Text, TextInput,
} from '@mantine/core';
import { IconAlertTriangle, IconEye, IconSparkles } from '@tabler/icons-react';
import {
  api, type CleanOps, type CleanResult, type Dataset, type FillAction, type Quality,
} from '../api';
import { useI18n, type I18nKey } from '../i18n';
import { notifyError, notifyOk } from '../notify';

type ColOps = NonNullable<CleanOps['columns']>[string];

interface Props {
  dataset: Dataset | null;
  opened: boolean;
  onClose: () => void;
  onDone: (ds: Dataset) => void;
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <Paper withBorder p="md" radius="md" bg="var(--mantine-color-body)">
      <Text size="xs" fw={700} tt="uppercase" c="dimmed" mb="sm" style={{ letterSpacing: 0.5 }}>{title}</Text>
      <Stack gap="sm">{children}</Stack>
    </Paper>
  );
}

const Stat = ({ label, value, warn }: { label: string; value: number | string; warn?: boolean }) => (
  <Paper withBorder p="xs" radius="sm">
    <Text size="xs" c="dimmed">{label}</Text>
    <Text fw={700} c={warn ? 'yellow' : undefined}>{typeof value === 'number' ? value.toLocaleString() : value}</Text>
  </Paper>
);

export default function CleanDrawer({ dataset, opened, onClose, onDone }: Props) {
  const { t, errorText } = useI18n();
  const [quality, setQuality] = useState<Quality | null>(null);
  const [target, setTarget] = useState<string | null>(null);
  const [conflictAction, setConflictAction] = useState<'drop_all' | 'keep_majority'>('keep_majority');
  const [trim, setTrim] = useState(true);
  const [dropEmpty, setDropEmpty] = useState(true);
  const [dropDup, setDropDup] = useState(true);
  const [cols, setCols] = useState<Record<string, ColOps>>({});
  const [mode, setMode] = useState<'new' | 'replace'>('new');
  const [name, setName] = useState('');
  const [preview, setPreview] = useState<CleanResult | null>(null);
  const [busy, setBusy] = useState(false);

  // Al abrir: informe de calidad y valores propuestos según los problemas encontrados.
  useEffect(() => {
    if (!opened || !dataset) return;
    setPreview(null);
    setName(`${dataset.name} (limpio)`);
    setMode('new');
    api.quality(dataset.id, target).then((q) => {
      setQuality(q);
      setTrim(q.columns.some((c) => c.whitespace > 0 || c.empty_strings > 0));
      setDropEmpty(q.empty_rows > 0);
      setDropDup(q.exact_duplicates > 0);
      setCols((cur) => Object.keys(cur).length ? cur : Object.fromEntries(q.columns.map((c) => [c.name, {
        drop: false, cast: c.mostly_numeric ? 'number' : 'keep', fill: 'keep' as FillAction, value: '',
      }])));
    }).catch((e) => notifyError(t('common.error'), errorText(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [opened, dataset?.id, target]);

  useEffect(() => { if (!opened) { setCols({}); setTarget(null); setQuality(null); } }, [opened]);

  const ops: CleanOps = useMemo(() => ({
    trim_whitespace: trim,
    drop_empty_rows: dropEmpty,
    drop_exact_duplicates: dropDup,
    conflicts: target ? { target, action: conflictAction } : null,
    columns: cols,
  }), [trim, dropEmpty, dropDup, target, conflictAction, cols]);

  // Cualquier cambio invalida la vista previa.
  useEffect(() => setPreview(null), [ops, mode]);

  const setCol = (c: string, patch: Partial<ColOps>) => setCols((s) => ({ ...s, [c]: { ...s[c], ...patch } }));

  const run = async (dryRun: boolean) => {
    if (!dataset) return;
    setBusy(true);
    try {
      const res = await api.clean(dataset.id, ops, dryRun, mode, name);
      if (dryRun) {
        setPreview(res);
      } else if (res.dataset) {
        notifyOk(t('clean.done', { name: res.dataset.name, rows: res.rows_after.toLocaleString() }));
        onDone(res.dataset);
        onClose();
      }
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    } finally {
      setBusy(false);
    }
  };

  const fillOptions: { value: FillAction; label: string }[] = (
    ['keep', 'drop_rows', 'value', 'mean', 'median', 'mode'] as FillAction[]
  ).map((v) => ({ value: v, label: t(`clean.fill.${v}` as I18nKey) }));

  const stepText = (s: CleanResult['steps'][number]) => {
    const p: Record<string, string | number> = {};
    for (const [k, v] of Object.entries(s.params)) p[k] = Array.isArray(v) ? v.join(', ') : String(v);
    if (p.how) p.how = t(`clean.how.${p.how}` as I18nKey);
    return t(`clean.step.${s.code}` as I18nKey, p);
  };

  return (
    <Drawer opened={opened} onClose={onClose} position="right" size="85%"
      title={<Group gap="xs"><IconSparkles size={18} /><Text fw={700}>{t('clean.title')}: {dataset?.name}</Text></Group>}>
      {!quality ? <Text c="dimmed">{t('clean.loading')}</Text> : (
        <Stack gap="md" pb="xl">
          <Text size="sm" c="dimmed">{t('clean.intro')}</Text>
          <SimpleGrid cols={{ base: 2, md: 4 }} spacing="xs">
            <Stat label={t('clean.rows')} value={quality.rows} />
            <Stat label={t('clean.exactDup')} value={quality.exact_duplicates} warn={quality.exact_duplicates > 0} />
            <Stat label={t('clean.emptyRows')} value={quality.empty_rows} warn={quality.empty_rows > 0} />
            <Stat label={t('clean.conflicts')} value={quality.conflicting_rows ?? '—'} warn={(quality.conflicting_rows ?? 0) > 0} />
          </SimpleGrid>

          <Section title={t('clean.secRows')}>
            <Checkbox checked={trim} onChange={(e) => setTrim(e.currentTarget.checked)}
              label={t('clean.trim')} description={t('clean.trimHint', {
                n: quality.columns.reduce((a, c) => a + c.whitespace + c.empty_strings, 0),
              })} />
            <Checkbox checked={dropEmpty} onChange={(e) => setDropEmpty(e.currentTarget.checked)}
              label={t('clean.dropEmpty')} description={t('clean.countRows', { n: quality.empty_rows })} />
            <Checkbox checked={dropDup} onChange={(e) => setDropDup(e.currentTarget.checked)}
              label={t('clean.dropDup')} description={t('clean.dropDupHint', { n: quality.exact_duplicates })} />
          </Section>

          <Section title={t('clean.secConflicts')}>
            <Text size="sm" c="dimmed">{t('clean.conflictsHint')}</Text>
            <Group align="end" gap="md">
              <Select label={t('clean.target')} placeholder={t('clean.targetNone')} w={260} clearable
                data={quality.columns.map((c) => c.name)} value={target} onChange={setTarget} />
              {target && (
                <SegmentedControl value={conflictAction} onChange={(v) => setConflictAction(v as typeof conflictAction)}
                  data={[
                    { value: 'keep_majority', label: t('clean.keepMajority') },
                    { value: 'drop_all', label: t('clean.dropAll') },
                  ]} />
              )}
            </Group>
            {target && (
              <>
                <Text size="sm">{t('clean.conflictsFound', {
                  rows: quality.conflicting_rows ?? 0, groups: quality.conflicting_groups ?? 0,
                })}</Text>
                <Text size="xs" c="dimmed">{t(conflictAction === 'keep_majority' ? 'clean.keepMajorityHint' : 'clean.dropAllHint')}</Text>
                {(quality.conflict_examples?.length ?? 0) > 0 && (
                  <Table.ScrollContainer minWidth={500} maxHeight={220}>
                    <Table fz="xs" withTableBorder striped>
                      <Table.Thead>
                        <Table.Tr>
                          {quality.columns.map((c) => <Table.Th key={c.name}>{c.name}</Table.Th>)}
                          <Table.Th>{t('clean.times')}</Table.Th>
                        </Table.Tr>
                      </Table.Thead>
                      <Table.Tbody>
                        {quality.conflict_examples!.map((r, i) => (
                          <Table.Tr key={i}>
                            {quality.columns.map((c) => (
                              <Table.Td key={c.name} fw={c.name === target ? 700 : undefined} maw={260}
                                style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                                {r[c.name] == null ? '—' : String(r[c.name])}
                              </Table.Td>
                            ))}
                            <Table.Td>{String(r._n ?? '')}</Table.Td>
                          </Table.Tr>
                        ))}
                      </Table.Tbody>
                    </Table>
                  </Table.ScrollContainer>
                )}
              </>
            )}
          </Section>

          <Section title={t('clean.secColumns')}>
            <Text size="sm" c="dimmed">{t('clean.columnsHint')}</Text>
            <Table.ScrollContainer minWidth={900}>
              <Table fz="sm" verticalSpacing={6} withTableBorder>
                <Table.Thead>
                  <Table.Tr>
                    <Table.Th>{t('clean.col')}</Table.Th>
                    <Table.Th>{t('clean.issues')}</Table.Th>
                    <Table.Th w={150}>{t('clean.cast')}</Table.Th>
                    <Table.Th w={200}>{t('clean.missing')}</Table.Th>
                    <Table.Th w={130}>{t('clean.value')}</Table.Th>
                    <Table.Th w={70}>{t('clean.drop')}</Table.Th>
                  </Table.Tr>
                </Table.Thead>
                <Table.Tbody>
                  {quality.columns.map((c) => {
                    const o = cols[c.name] ?? {};
                    const off = !!o.drop;
                    return (
                      <Table.Tr key={c.name} style={{ opacity: off ? 0.45 : 1 }}>
                        <Table.Td>
                          <Text size="sm" fw={600}>{c.name}</Text>
                          <Text size="xs" c="dimmed">{t(`train.kind.${c.kind}`)} · {c.n_unique.toLocaleString()} {t('clean.distinct')}</Text>
                        </Table.Td>
                        <Table.Td>
                          <Group gap={4}>
                            {c.missing > 0 && <Badge size="sm" variant="light" color="yellow">{t('clean.badgeMissing', { n: c.missing })}</Badge>}
                            {c.whitespace > 0 && <Badge size="sm" variant="light" color="gray">{t('clean.badgeSpaces', { n: c.whitespace })}</Badge>}
                            {c.empty_strings > 0 && <Badge size="sm" variant="light" color="gray">{t('clean.badgeEmpty', { n: c.empty_strings })}</Badge>}
                            {c.mostly_numeric && (
                              <Badge size="sm" variant="light" color="orange" title={(c.non_numeric_examples ?? []).join(' · ')}>
                                {t('clean.badgeNumeric', { ex: (c.non_numeric_examples ?? []).slice(0, 2).join(', ') })}
                              </Badge>
                            )}
                            {!c.missing && !c.whitespace && !c.empty_strings && !c.mostly_numeric &&
                              <Text size="xs" c="dimmed">{t('clean.noIssues')}</Text>}
                          </Group>
                        </Table.Td>
                        <Table.Td>
                          <Select size="xs" disabled={off} value={o.cast ?? 'keep'} allowDeselect={false}
                            onChange={(v) => setCol(c.name, { cast: v as ColOps['cast'] })}
                            data={['keep', 'number', 'text'].map((v) => ({ value: v, label: t(`clean.castTo.${v}` as I18nKey) }))} />
                        </Table.Td>
                        <Table.Td>
                          <Select size="xs" disabled={off} value={o.fill ?? 'keep'} allowDeselect={false}
                            onChange={(v) => setCol(c.name, { fill: v as FillAction })} data={fillOptions} />
                        </Table.Td>
                        <Table.Td>
                          {o.fill === 'value' && (
                            <TextInput size="xs" placeholder="0" value={o.value ?? ''}
                              onChange={(e) => { const v = e.currentTarget.value; setCol(c.name, { value: v }); }} />
                          )}
                        </Table.Td>
                        <Table.Td>
                          <Checkbox checked={off} onChange={(e) => { const v = e.currentTarget.checked; setCol(c.name, { drop: v }); }}
                            aria-label={`${t('clean.drop')} ${c.name}`} />
                        </Table.Td>
                      </Table.Tr>
                    );
                  })}
                </Table.Tbody>
              </Table>
            </Table.ScrollContainer>
          </Section>

          <Section title={t('clean.secResult')}>
            <Radio.Group value={mode} onChange={(v) => setMode(v as 'new' | 'replace')}>
              <Stack gap="xs">
                <Radio value="new" label={t('clean.modeNew')} description={t('clean.modeNewHint')} />
                <Radio value="replace" label={t('clean.modeReplace')} description={t('clean.modeReplaceHint')} />
              </Stack>
            </Radio.Group>
            {mode === 'new' && (
              <TextInput label={t('clean.newName')} w={320} value={name} onChange={(e) => setName(e.currentTarget.value)} />
            )}
            {mode === 'replace' && (
              <Alert color="yellow" variant="light" icon={<IconAlertTriangle size={18} />}>{t('clean.replaceWarn')}</Alert>
            )}
          </Section>

          {preview && (
            <Section title={t('clean.secPreview')}>
              <Text size="sm" fw={600}>{t('clean.fromTo', {
                before: preview.rows_before.toLocaleString(), after: preview.rows_after.toLocaleString(),
              })}</Text>
              {preview.steps.length === 0
                ? <Text size="sm" c="dimmed">{t('clean.nothing')}</Text>
                : (
                  <Stack gap={4}>
                    {preview.steps.map((s, i) => <Text key={i} size="sm">• {stepText(s)}</Text>)}
                  </Stack>
                )}
              <ScrollArea.Autosize mah={260}>
                <Table fz="xs" withTableBorder striped>
                  <Table.Thead>
                    <Table.Tr>{preview.columns_after.map((c) => <Table.Th key={c}>{c}</Table.Th>)}</Table.Tr>
                  </Table.Thead>
                  <Table.Tbody>
                    {preview.preview.map((r, i) => (
                      <Table.Tr key={i}>
                        {preview.columns_after.map((c) => (
                          <Table.Td key={c} maw={260} style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {r[c] == null ? <Text span c="dimmed" size="xs">{t('common.empty')}</Text> : String(r[c])}
                          </Table.Td>
                        ))}
                      </Table.Tr>
                    ))}
                  </Table.Tbody>
                </Table>
              </ScrollArea.Autosize>
            </Section>
          )}

          <Group justify="flex-end">
            <Button variant="default" onClick={onClose}>{t('common.cancel')}</Button>
            <Button variant="light" leftSection={<IconEye size={16} />} loading={busy} onClick={() => run(true)}>
              {t('clean.preview')}
            </Button>
            <Button leftSection={<IconSparkles size={16} />} loading={busy} disabled={!preview}
              onClick={() => {
                if (mode === 'replace' && !window.confirm(t('common.confirmDelete'))) return;
                run(false);
              }}>
              {t('clean.apply')}
            </Button>
          </Group>
          {!preview && <Text size="xs" c="dimmed" ta="right">{t('clean.previewFirst')}</Text>}
        </Stack>
      )}
    </Drawer>
  );
}
