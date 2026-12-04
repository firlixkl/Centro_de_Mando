// Evaluar un modelo ya entrenado con otro dataset (p. ej. datos nuevos o de
// otro origen) y guardar el resultado en su historial.
import { useEffect, useState } from 'react';
import { Button, Group, Select, Stack, Table, Text } from '@mantine/core';
import { IconPlayerPlay } from '@tabler/icons-react';
import { api, defaultMetric, type Dataset, type Evaluation, type Model } from '../api';
import { useI18n, type I18nKey } from '../i18n';
import { notifyError } from '../notify';
import MetricsView, { fmtMetric } from './MetricsView';

export default function EvaluatePanel({ model }: { model: Model }) {
  const { t, errorText } = useI18n();
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [datasetId, setDatasetId] = useState<string | null>(null);
  const [history, setHistory] = useState<Evaluation[]>([]);
  const [shown, setShown] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const primary = model.metrics.primary ?? defaultMetric(model.task);
  const needed = [model.target, ...Object.keys(model.features)];
  const fits = (d: Dataset) => needed.every((c) => d.columns.includes(c));

  useEffect(() => {
    Promise.all([api.datasets(), api.evaluations(model.id)])
      .then(([ds, ev]) => {
        setDatasets(ds);
        setHistory(ev);
        setShown(ev[0]?.id ?? null);
        // Por defecto, otro dataset que tenga todas las columnas; si no hay, el suyo.
        const ok = ds.filter((d) => fits(d));
        const pick = ok.find((d) => d.id !== model.dataset_id) ?? ok[0];
        setDatasetId(pick ? String(pick.id) : null);
      })
      .catch((e) => notifyError(t('common.error'), errorText(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [model.id]);

  const run = async () => {
    if (!datasetId) return;
    setBusy(true);
    try {
      const ev = await api.evaluate(model.id, Number(datasetId));
      setHistory((h) => [ev, ...h]);
      setShown(ev.id);
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    } finally {
      setBusy(false);
    }
  };

  const current = history.find((e) => e.id === shown);
  const own = model.metrics[primary] as number | undefined;

  return (
    <Stack gap="sm">
      <Text size="sm" c="dimmed">{t('evaluate.intro')}</Text>
      <Group align="end">
        <Select
          label={t('data.select')}
          w={320}
          value={datasetId}
          allowDeselect={false}
          onChange={setDatasetId}
          data={datasets.map((d) => ({
            value: String(d.id),
            disabled: !fits(d),
            label: `${d.name} (${d.n_rows.toLocaleString()} ${t('common.rows')})${d.id === model.dataset_id ? ` · ${t('evaluate.sameDataset')}` : ''}${fits(d) ? '' : ` · ${t('evaluate.missingCols')}`}`,
          }))}
        />
        <Button leftSection={<IconPlayerPlay size={16} />} onClick={run} loading={busy} disabled={!datasetId}>
          {t('evaluate.run')}
        </Button>
      </Group>
      <Text size="xs" c="dimmed">{t('evaluate.columns', { cols: needed.join(', ') })}</Text>

      {current && (
        <Stack gap="xs" mt="xs">
          <Text size="sm" fw={600}>
            {t('evaluate.result', {
              name: current.dataset_name, rows: current.metrics.rows.toLocaleString(),
              metric: t(`metrics.${primary}` as I18nKey),
              own: fmtMetric(primary, own), other: fmtMetric(primary, current.metrics[primary] as number),
            })}
          </Text>
          {current.metrics.dropped > 0 && (
            <Text size="xs" c="dimmed">{t('evaluate.dropped', { n: current.metrics.dropped })}</Text>
          )}
          {current.metrics.threshold != null && (
            <Text size="xs" c="dimmed">{t('evaluate.withThreshold', { v: current.metrics.threshold.toFixed(2) })}</Text>
          )}
          <MetricsView compact task={model.task} metrics={{ ...current.metrics, primary, cv: undefined }} labelNames={model.label_names} />
        </Stack>
      )}

      {history.length > 0 && (
        <Stack gap={4} mt="xs">
          <Text size="sm" fw={500}>{t('evaluate.history')}</Text>
          <Table fz="xs" highlightOnHover verticalSpacing={4}>
            <Table.Thead>
              <Table.Tr>
                <Table.Th>{t('models.created')}</Table.Th>
                <Table.Th>{t('models.dataset')}</Table.Th>
                <Table.Th ta="right">{t('common.rows')}</Table.Th>
                <Table.Th ta="right">{t(`metrics.${primary}` as I18nKey)}</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {history.map((e) => (
                <Table.Tr key={e.id} onClick={() => setShown(e.id)} style={{ cursor: 'pointer' }}
                  bg={e.id === shown ? 'var(--mantine-color-default-hover)' : undefined}>
                  <Table.Td>{new Date(e.created_at).toLocaleString()}</Table.Td>
                  <Table.Td>{e.dataset_name}</Table.Td>
                  <Table.Td ta="right">{e.metrics.rows.toLocaleString()}</Table.Td>
                  <Table.Td ta="right" fw={600}>{fmtMetric(primary, e.metrics[primary] as number)}</Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        </Stack>
      )}
    </Stack>
  );
}
