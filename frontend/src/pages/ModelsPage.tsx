// Modelos: lista de modelos guardados, métricas, curva, nombres de clases, probar y borrar.
import { useEffect, useState } from 'react';
import {
  Accordion, Badge, Button, Card, Group, Progress, SimpleGrid, Stack, Text, TextInput, Textarea, Title,
} from '@mantine/core';
import { IconDeviceFloppy, IconTrash, IconWand } from '@tabler/icons-react';
import { api, type Algorithm, type Model, type Param, type Prediction } from '../api';
import { useI18n } from '../i18n';
import { notifyError, notifyOk } from '../notify';
import LearningCurve from '../components/LearningCurve';
import ModelExplanation from '../components/ModelExplanation';
import MetricsView, { classText } from '../components/MetricsView';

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

  if (models.length === 0) return <Text c="dimmed">{t('models.none')}</Text>;

  return (
    <Stack maw={1000}>
      {models.map((m) => (
        <Card key={m.id} withBorder>
          <Stack gap="sm">
            <Group justify="space-between">
              <Group gap="xs">
                <Title order={5}>{m.name}</Title>
                <Badge variant="light">{algoLabel(m.algorithm)}</Badge>
                <Badge variant="light" color="gray">
                  {t(m.task === 'classification' ? 'train.classification' : 'train.regression')}
                </Badge>
              </Group>
              <Button size="xs" variant="subtle" color="red" leftSection={<IconTrash size={14} />} onClick={() => remove(m.id)}>
                {t('common.delete')}
              </Button>
            </Group>
            <Text size="xs" c="dimmed">
              {t('models.dataset')}: {m.dataset_name ?? '—'} · {t('models.target')}: {m.target} · {t('models.created')}: {new Date(m.created_at).toLocaleString()}
            </Text>
            <MetricsView task={m.task} metrics={m.metrics} labelNames={m.label_names} />
            {/* multiple: cada panel se abre y se cierra por separado */}
            <Accordion variant="separated" multiple>
              <Accordion.Item value="test">
                <Accordion.Control>{t('models.test')}</Accordion.Control>
                <Accordion.Panel><Tester model={m} /></Accordion.Panel>
              </Accordion.Item>
              <Accordion.Item value="labels">
                <Accordion.Control>{t('models.labels')}</Accordion.Control>
                <Accordion.Panel>
                  {m.task === 'classification'
                    ? <LabelEditor model={m} onSaved={replace} />
                    : <Text size="sm" c="dimmed">{t('models.regressionNoLabels')}</Text>}
                </Accordion.Panel>
              </Accordion.Item>
              <Accordion.Item value="curve">
                <Accordion.Control>{t('models.curve')}</Accordion.Control>
                <Accordion.Panel>
                  {m.history
                    ? <LearningCurve points={m.history.points} xAxis={m.history.x_axis}
                        metric={m.history.metric} stoppedEarly={m.history.stopped_early} />
                    : <Text size="sm" c="dimmed">{t('models.noCurve')}</Text>}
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
        </Card>
      ))}
    </Stack>
  );
}
