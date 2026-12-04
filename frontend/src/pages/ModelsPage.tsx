// Modelos: lista de modelos guardados, métricas, curva, nombres de clases, probar y borrar.
import { useEffect, useState } from 'react';
import {
  Accordion, ActionIcon, Badge, Button, Card, Collapse, Group, Progress, SimpleGrid, Stack, Text, TextInput,
  Textarea, Tooltip, UnstyledButton,
} from '@mantine/core';
import { IconChevronRight, IconDeviceFloppy, IconRefresh, IconSearch, IconTrash, IconWand } from '@tabler/icons-react';
import { api, ApiError, defaultMetric, type Algorithm, type Model, type Param, type Prediction } from '../api';
import { useI18n, type I18nKey } from '../i18n';
import { watchJob } from '../jobs';
import EvaluatePanel from '../components/EvaluatePanel';
import ThresholdPanel from '../components/ThresholdPanel';
import { notifyError, notifyOk } from '../notify';
import ModelExplanation from '../components/ModelExplanation';
import ModelInsights from '../components/ModelInsights';
import MetricsView, { classText, fmtMetric } from '../components/MetricsView';

// Cada desplegable con su propio recuadro más oscuro, de lado a lado hasta la
// flecha, para que se vea que se puede pulsar.
const ACCORDION_STYLES = {
  item: {
    backgroundColor: 'var(--mantine-color-body)',
    border: '1px solid var(--mantine-color-default-border)',
    borderRadius: 'var(--mantine-radius-md)',
  },
  control: { borderRadius: 'var(--mantine-radius-md)' },
  label: { fontWeight: 500 },
};

function Tester({ model }: { model: Model }) {
  const { t, errorText } = useI18n();
  const [values, setValues] = useState<Record<string, string>>({});
  const [result, setResult] = useState<Prediction | null>(null);
  const [busy, setBusy] = useState(false);
  const names = model.label_names;

  const run = async () => {
    setBusy(true);
    try {
      const { results } = await api.predict(model.id, [values]);
      setResult(results[0]);
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    } finally {
      setBusy(false);
    }
  };

  const probs = Object.entries(result?.probabilities ?? {}).sort((a, b) => b[1] - a[1]).slice(0, 8);
  const shown = (p: Prediction) =>
    typeof p.prediction === 'number' ? String(Number(p.prediction.toFixed(4))) : classText(String(p.prediction), names);

  return (
    <Stack gap="sm">
      <Text size="sm" fw={500}>{t('models.inputs')}</Text>
      <SimpleGrid cols={{ base: 1, sm: 2 }}>
        {Object.entries(model.features).map(([col, kind]) => {
          const Input = kind === 'text' ? Textarea : TextInput;
          return (
            <Input key={col} label={col} description={t(`train.kind.${kind}`)} autosize={kind === 'text' || undefined}
              value={values[col] ?? ''}
              onChange={(e: React.ChangeEvent<HTMLInputElement | HTMLTextAreaElement>) => {
                const v = e.currentTarget.value; // leer antes: React reutiliza el evento
                setValues((s) => ({ ...s, [col]: v }));
              }} />
          );
        })}
      </SimpleGrid>
      <Group>
        <Button leftSection={<IconWand size={16} />} onClick={run} loading={busy}>{t('models.predict')}</Button>
        {result && (
          <Text>
            {t('models.prediction')}: <Text span fw={700} c="teal">{shown(result)}</Text>
          </Text>
        )}
      </Group>
      {probs.length > 0 && (
        <Stack gap={4} maw={460}>
          {probs.map(([label, p]) => (
            <Group key={label} gap="xs" wrap="nowrap">
              <Text size="xs" w={160} truncate>{classText(label, names)}</Text>
              <Progress value={p * 100} flex={1} />
              <Text size="xs" w={48} ta="right">{(p * 100).toFixed(1)}%</Text>
            </Group>
          ))}
        </Stack>
      )}
    </Stack>
  );
}

function LabelEditor({ model, onSaved }: { model: Model; onSaved: (m: Model) => void }) {
  const { t, errorText } = useI18n();
  const classes = model.metrics.classes ?? [];
  const [names, setNames] = useState<Record<string, string>>(model.label_names);
  const [busy, setBusy] = useState(false);

  const save = async () => {
    setBusy(true);
    try {
      onSaved(await api.setLabels(model.id, names));
      notifyOk(t('models.labelsSaved'));
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Stack gap="sm">
      <Text size="sm" c="dimmed">{t('models.labelsHint')}</Text>
      <SimpleGrid cols={{ base: 1, sm: 2, md: 3 }}>
        {classes.slice(0, 100).map((c) => (
          <TextInput key={c} label={c} placeholder={c} value={names[c] ?? ''}
            onChange={(e) => {
              const v = e.currentTarget.value;
              setNames((s) => ({ ...s, [c]: v }));
            }} />
        ))}
      </SimpleGrid>
      <Group>
        <Button variant="light" leftSection={<IconDeviceFloppy size={16} />} onClick={save} loading={busy}>
          {t('models.saveLabels')}
        </Button>
      </Group>
    </Stack>
  );
}

export default function ModelsPage() {
  const { t, loc, errorText } = useI18n();
  const [models, setModels] = useState<Model[]>([]);
  const [algorithms, setAlgorithms] = useState<Algorithm[]>([]);
  const [generalParams, setGeneralParams] = useState<Param[]>([]);

  const load = () =>
    Promise.all([api.models(), api.algorithms(), api.trainingOptions()])
      .then(([m, a, g]) => { setModels(m); setAlgorithms(a); setGeneralParams(g); })
      .catch((e) => notifyError(t('common.error'), errorText(e)));

  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { load(); }, []);

  const remove = async (id: number) => {
    if (!window.confirm(t('common.confirmDelete'))) return;
    try {
      await api.deleteModel(id);
      await load();
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    }
  };

  const replace = (m: Model) => setModels((list) => list.map((x) => (x.id === m.id ? m : x)));
  const algoLabel = (key: string) => loc(algorithms.find((a) => a.key === key)?.label) || key;

  // Reentrenar con un clic: mismos datos, columnas y parámetros; sale un modelo nuevo.
  const [retraining, setRetraining] = useState<Record<number, number>>({});
  const retrain = async (m: Model) => {
    try {
      const job = await api.retrain(m.id);
      setRetraining((r) => ({ ...r, [m.id]: 0 }));
      const final = await watchJob(job.id, (j) => setRetraining((r) => ({ ...r, [m.id]: j.progress }))).done;
      if (final.state === 'done' && final.model_id != null) {
        await load();
        setOpen((cur) => new Set(cur).add(final.model_id!));
        notifyOk(t('models.retrained', { name: m.name }));
      } else if (final.error) {
        notifyError(t('common.error'), errorText(new ApiError(final.error.code, final.error.message)));
      }
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    } finally {
      setRetraining((r) => { const next = { ...r }; delete next[m.id]; return next; });
    }
  };

  const [open, setOpen] = useState<Set<number>>(new Set());
  const [query, setQuery] = useState('');
  const toggle = (id: number) => setOpen((cur) => {
    const next = new Set(cur);
    if (next.has(id)) next.delete(id); else next.add(id);
    return next;
  });

  if (models.length === 0) return <Text c="dimmed">{t('models.none')}</Text>;

  const q = query.trim().toLowerCase();
  const shown = models.filter((m) => !q || [m.name, m.dataset_name ?? '', m.target, algoLabel(m.algorithm)]
    .some((x) => x.toLowerCase().includes(q)));
  const keyMetric = (m: Model) => {
    const k = m.metrics.primary ?? defaultMetric(m.task);
    return { label: t(`metrics.${k}` as I18nKey), value: fmtMetric(k, m.metrics[k] as number) };
  };

  return (
    <Stack maw={1000} gap="sm">
      <Group justify="space-between">
        <TextInput placeholder={t('models.search')} leftSection={<IconSearch size={16} />}
          value={query} onChange={(e) => setQuery(e.currentTarget.value)} w={320} />
        <Group gap="xs">
          <Text size="sm" c="dimmed">{shown.length} / {models.length}</Text>
          <Button size="xs" variant="default" onClick={() => setOpen(new Set(shown.map((m) => m.id)))}>{t('models.expandAll')}</Button>
          <Button size="xs" variant="default" onClick={() => setOpen(new Set())}>{t('models.collapseAll')}</Button>
        </Group>
      </Group>

      {shown.map((m) => {
        const isOpen = open.has(m.id);
        const km = keyMetric(m);
        return (
          <Card key={m.id} withBorder padding="sm">
            {/* Cabecera compacta: siempre visible; al pulsarla se despliega el resto */}
            <Group justify="space-between" wrap="nowrap" gap="sm">
              <UnstyledButton onClick={() => toggle(m.id)} style={{ flex: 1, minWidth: 0 }} aria-expanded={isOpen}>
                <Group gap="sm" wrap="nowrap">
                  <IconChevronRight size={18} style={{ flexShrink: 0, transition: 'transform 150ms', transform: isOpen ? 'rotate(90deg)' : 'none' }} />
                  <Stack gap={2} style={{ minWidth: 0 }}>
                    <Group gap="xs" wrap="nowrap">
                      <Text fw={600} truncate>{m.name}</Text>
                      <Badge size="sm" variant="light" style={{ flexShrink: 0 }}>{algoLabel(m.algorithm)}</Badge>
                      <Badge size="sm" variant="light" color="gray" style={{ flexShrink: 0 }}>
                        {t(m.task === 'classification' ? 'train.classification' : 'train.regression')}
                      </Badge>
                    </Group>
                    <Text size="xs" c="dimmed" truncate>
                      {t('models.dataset')}: {m.dataset_name ?? '—'} · {t('models.target')}: {m.target} · {new Date(m.created_at).toLocaleString()}
                    </Text>
                  </Stack>
                  <Stack gap={0} align="flex-end" ml="auto" style={{ flexShrink: 0 }}>
                    <Text size="xs" c="dimmed">{km.label}</Text>
                    <Text fw={700}>{km.value}</Text>
                  </Stack>
                </Group>
              </UnstyledButton>
              <Tooltip label={retraining[m.id] != null
                ? `${t('train.training')} ${Math.round(retraining[m.id] * 100)} %` : t('models.retrain')}>
                <ActionIcon variant="subtle" onClick={() => retrain(m)} loading={retraining[m.id] != null}
                  aria-label={t('models.retrain')}>
                  <IconRefresh size={16} />
                </ActionIcon>
              </Tooltip>
              <Tooltip label={t('common.delete')}>
                <ActionIcon variant="subtle" color="red" onClick={() => remove(m.id)} aria-label={t('common.delete')}>
                  <IconTrash size={16} />
                </ActionIcon>
              </Tooltip>
            </Group>

            <Collapse expanded={isOpen}>
              <Stack gap="sm" mt="md">
                <MetricsView task={m.task} metrics={m.metrics} labelNames={m.label_names} />
                {/* multiple: cada panel se abre y se cierra por separado */}
                <Accordion variant="separated" multiple styles={ACCORDION_STYLES}>
                  <Accordion.Item value="test">
                    <Accordion.Control>{t('models.test')}</Accordion.Control>
                    <Accordion.Panel><Tester model={m} /></Accordion.Panel>
                  </Accordion.Item>
                  <Accordion.Item value="insights">
                    <Accordion.Control>{t('models.learning')}</Accordion.Control>
                    <Accordion.Panel><ModelInsights model={m} /></Accordion.Panel>
                  </Accordion.Item>
                  {m.task === 'classification' && (m.metrics.classes?.length ?? 0) === 2 && (
                    <Accordion.Item value="threshold">
                      <Accordion.Control>{t('threshold.title')}</Accordion.Control>
                      <Accordion.Panel><ThresholdPanel model={m} onSaved={replace} /></Accordion.Panel>
                    </Accordion.Item>
                  )}
                  <Accordion.Item value="evaluate">
                    <Accordion.Control>{t('evaluate.title')}</Accordion.Control>
                    <Accordion.Panel><EvaluatePanel model={m} /></Accordion.Panel>
                  </Accordion.Item>
                  <Accordion.Item value="labels">
                    <Accordion.Control>{t('models.labels')}</Accordion.Control>
                    <Accordion.Panel>
                      {m.task === 'classification'
                        ? <LabelEditor model={m} onSaved={replace} />
                        : <Text size="sm" c="dimmed">{t('models.regressionNoLabels')}</Text>}
                    </Accordion.Panel>
                  </Accordion.Item>
                  <Accordion.Item value="params">
                    <Accordion.Control>{t('models.params')}</Accordion.Control>
                    <Accordion.Panel>
                      <ModelExplanation model={m} generalParams={generalParams}
                        algorithm={algorithms.find((a) => a.key === m.algorithm)} />
                    </Accordion.Panel>
                  </Accordion.Item>
                </Accordion>
              </Stack>
            </Collapse>
          </Card>
        );
      })}
    </Stack>
  );
}
