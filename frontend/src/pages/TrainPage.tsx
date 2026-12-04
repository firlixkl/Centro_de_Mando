// Entrenar: dataset -> objetivo y tipo de problema -> columnas -> algoritmo y parámetros.
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Alert, Badge, Box, Button, Card, Checkbox, Collapse, Divider, Group, NumberInput, Paper, Progress,
  SegmentedControl, Select, SimpleGrid, Slider, Stack, Switch, Table, Text, TextInput, Title,
} from '@mantine/core';
import { IconAlertTriangle, IconPlayerPlay, IconPlayerStop } from '@tabler/icons-react';
import {
  api, ApiError, CLASSIFICATION_METRICS, REGRESSION_METRICS, defaultMetric, type Algorithm,
  type ColumnProfile, type Dataset, type Group as ModelGroup, type Job, type Kind, type MetricKey,
  type Model, type Param, type PresetConfig, type Task,
} from '../api';
import { watchJob } from '../jobs';
import { useI18n } from '../i18n';
import type { I18nKey } from '../i18n';
import { notifyError, notifyOk } from '../notify';
import AdvancedPanel from '../components/AdvancedPanel';
import LearningCurve from '../components/LearningCurve';
import MetricsView from '../components/MetricsView';
import ModelInsights from '../components/ModelInsights';
import ParamGroups from '../components/ParamGroups';

const KINDS: Kind[] = ['numeric', 'categorical', 'text'];

type Values = Record<string, unknown>;
const defaults = (ps: Param[] = []): Values => Object.fromEntries(ps.map((p) => [p.name, p.default]));

export default function TrainPage() {
  const { t, loc, errorText } = useI18n();
  const [datasets, setDatasets] = useState<Dataset[]>([]);
  const [algorithms, setAlgorithms] = useState<Algorithm[]>([]);
  const [datasetId, setDatasetId] = useState<number | null>(null);
  const [profile, setProfile] = useState<ColumnProfile[]>([]);
  const [target, setTarget] = useState<string | null>(null);
  const [task, setTask] = useState<Task>('classification');
  const [selected, setSelected] = useState<Record<string, boolean>>({});
  const [kinds, setKinds] = useState<Record<string, Kind>>({});
  const [algoKey, setAlgoKey] = useState<string | null>(null);
  const [params, setParams] = useState<Record<string, unknown>>({});
  const [testPct, setTestPct] = useState(20);
  const [name, setName] = useState('');
  const [result, setResult] = useState<Model | null>(null);
  // Modo avanzado (se recuerda entre visitas; apagado por defecto).
  const [advOn, setAdvOn] = useState(() => localStorage.getItem('advanced') === '1');
  const [generalParams, setGeneralParams] = useState<Param[]>([]);
  const [general, setGeneral] = useState<Values>({});
  const [modelAdv, setModelAdv] = useState<Values>({});
  const pendingPreset = useRef<PresetConfig | null>(null);
  // Cómo se mide: métrica principal, validación cruzada, examen fijo y grupo.
  const [metric, setMetric] = useState<MetricKey>('f1_macro');
  const [cvOn, setCvOn] = useState(() => localStorage.getItem('cv') === '1');
  const [cvFolds, setCvFolds] = useState(5);
  const [fixedTest, setFixedTest] = useState(true);
  const [groups, setGroups] = useState<ModelGroup[]>([]);
  const [groupId, setGroupId] = useState<string | null>(null);
  // Entrenamiento en segundo plano.
  const [job, setJob] = useState<Job | null>(null);
  const stopWatch = useRef<(() => void) | null>(null);
  const training = job?.state === 'queued' || job?.state === 'running';

  useEffect(() => () => stopWatch.current?.(), []);

  useEffect(() => {
    Promise.all([api.datasets(), api.algorithms(), api.trainingOptions(), api.groups()])
      .then(([ds, al, gen, gr]) => {
        setGroups(gr);
        setDatasets(ds);
        setAlgorithms(al);
        setGeneralParams(gen);
        setGeneral(defaults(gen));
        setDatasetId(ds[0]?.id ?? null);
      })
      .catch((e) => notifyError(t('common.error'), errorText(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Al cambiar de dataset: perfil de columnas y valores por defecto.
  useEffect(() => {
    setProfile([]);
    setTarget(null);
    setResult(null);
    if (datasetId == null) return;
    api.profile(datasetId).then((p) => {
      setProfile(p.columns);
      setKinds(Object.fromEntries(p.columns.map((c) => [c.name, c.kind])));
      setSelected(Object.fromEntries(p.columns.map((c) => [c.name, true])));
      const last = p.columns[p.columns.length - 1];
      if (last) chooseTarget(last.name, p.columns);
    }).catch((e) => notifyError(t('common.error'), errorText(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetId]);

  const chooseTarget = (col: string | null, cols = profile) => {
    setTarget(col);
    const info = cols.find((c) => c.name === col);
    if (info) setTask(info.suggested_task);
  };

  // La métrica tiene que corresponder a la tarea.
  const metricChoices = task === 'classification' ? CLASSIFICATION_METRICS : REGRESSION_METRICS;
  useEffect(() => {
    if (!metricChoices.includes(metric)) setMetric(defaultMetric(task));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [task]);

  const usable = useMemo(() => algorithms.filter((a) => a.tasks.includes(task)), [algorithms, task]);
  const algo = usable.find((a) => a.key === algoKey);

  // Si el algoritmo elegido no vale para la tarea, se pasa al primero que sí.
  useEffect(() => {
    if (!usable.some((a) => a.key === algoKey)) setAlgoKey(usable[0]?.key ?? null);
  }, [usable, algoKey]);

  // Al cambiar de algoritmo: sus valores por defecto, o los del preset que se está cargando.
  useEffect(() => {
    const preset = pendingPreset.current?.algorithm === algo?.key ? pendingPreset.current : null;
    pendingPreset.current = null;
    setParams({ ...defaults(algo?.params), ...(preset?.params ?? {}) });
    setModelAdv({ ...defaults(algo?.advanced_params), ...(preset?.advanced?.model ?? {}) });
  }, [algo]);

  const loadPreset = (c: PresetConfig) => {
    setGeneral({ ...defaults(generalParams), ...(c.advanced?.general ?? {}) });
    if (c.test_size) setTestPct(Math.round(c.test_size * 100));
    if (c.metric) setMetric(c.metric);
    if (c.cv_folds != null) { setCvOn(c.cv_folds > 0); if (c.cv_folds > 0) setCvFolds(c.cv_folds); }
    if (c.fixed_test != null) setFixedTest(c.fixed_test);
    if (c.algorithm === algoKey && c.task === task) {
      setParams({ ...defaults(algo?.params), ...c.params });
      setModelAdv({ ...defaults(algo?.advanced_params), ...(c.advanced?.model ?? {}) });
    } else {
      pendingPreset.current = c;
      setTask(c.task);
      setAlgoKey(c.algorithm);
    }
  };

  const currentConfig = (): PresetConfig | null =>
    algo ? {
      algorithm: algo.key, task, params, advanced: { general, model: modelAdv }, test_size: testPct / 100,
      metric, cv_folds: cvOn ? cvFolds : 0, fixed_test: fixedTest,
    } : null;

  const toggleCv = (on: boolean) => {
    localStorage.setItem('cv', on ? '1' : '0');
    setCvOn(on);
  };

  const toggleAdvanced = (on: boolean) => {
    localStorage.setItem('advanced', on ? '1' : '0');
    setAdvOn(on);
  };

  const features = Object.fromEntries(
    profile.filter((c) => c.name !== target && selected[c.name]).map((c) => [c.name, kinds[c.name]]),
  ) as Record<string, Kind>;

  const follow = (id: string) => {
    const w = watchJob(id, setJob);
    stopWatch.current = w.stop;
    w.done.then(async (j) => {
      if (j.state === 'done' && j.model_id != null) {
        setResult(await api.model(j.model_id));
        notifyOk(t('train.done'));
      } else if (j.state === 'cancelled') {
        notifyOk(t('train.cancelled'));
      } else if (j.error) {
        notifyError(t('common.error'), errorText(new ApiError(j.error.code, j.error.message)));
      }
    }).catch((e) => {
      notifyError(t('common.error'), errorText(e));
      setJob(null);
    });
  };

  const submit = async () => {
    if (datasetId == null || !target || !algo) return;
    setResult(null);
    try {
      const j = await api.startJob({
        dataset_id: datasetId, target, task, algorithm: algo.key, features, params,
        test_size: testPct / 100, name: name.trim() || undefined,
        // Sin modo avanzado se usan los valores por defecto del backend.
        advanced: advOn ? { general, model: modelAdv } : {},
        metric, cv_folds: cvOn ? cvFolds : 0, fixed_test: fixedTest,
        group_id: groupId ? Number(groupId) : null,
      });
      setJob(j);
      follow(j.id);
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    }
  };

  const targetInfo = profile.find((c) => c.name === target);
  const fewValues = task === 'regression' && targetInfo && targetInfo.n_unique <= 10;

  if (datasets.length === 0) return <Text c="dimmed">{t('train.noDatasets')}</Text>;

  return (
    <Stack maw={1000}>
      <Card withBorder>
        <Stack gap="sm">
          <Title order={5}>{t('train.step1')}</Title>
          <Select
            label={t('data.select')}
            w={300}
            value={datasetId?.toString() ?? null}
            allowDeselect={false}
            onChange={(v) => setDatasetId(v ? Number(v) : null)}
            data={datasets.map((d) => ({ value: String(d.id), label: `${d.name} (${d.n_rows.toLocaleString()} ${t('common.rows')})` }))}
          />
        </Stack>
      </Card>

      {profile.length > 0 && (
        <Card withBorder>
          <Stack gap="sm">
            <Title order={5}>{t('train.step2')}</Title>
            <Group align="end">
              <Select
                label={t('train.target')}
                w={300}
                value={target}
                allowDeselect={false}
                onChange={(v) => chooseTarget(v)}
                data={profile.map((c) => c.name)}
                searchable
              />
              <Stack gap={4}>
                <Text size="sm" fw={500}>{t('train.task')}</Text>
                <SegmentedControl
                  value={task}
                  onChange={(v) => setTask(v as Task)}
                  data={[
                    { value: 'classification', label: t('train.classification') },
                    { value: 'regression', label: t('train.regression') },
                  ]}
                />
              </Stack>
            </Group>
            <Text size="xs" c="dimmed">{t(task === 'classification' ? 'train.classificationHint' : 'train.regressionHint')}</Text>
            {fewValues && (
              <Alert color="yellow" variant="light" icon={<IconAlertTriangle size={18} />} p="xs">
                <Text size="sm">{t('train.fewValuesRegression', { n: targetInfo!.n_unique })}</Text>
              </Alert>
            )}

            <Text size="sm" fw={500} mt="sm">{t('train.features')}</Text>
            <Text size="xs" c="dimmed">{t('train.featuresHint')}</Text>
            <Table.ScrollContainer minWidth={500} maxHeight={360}>
              <Table fz="sm" verticalSpacing={4}>
                <Table.Tbody>
                  {profile.filter((c) => c.name !== target).map((c) => (
                    <Table.Tr key={c.name}>
                      <Table.Td w={40}>
                        <Checkbox
                          checked={!!selected[c.name]}
                          onChange={(e) => {
                            const checked = e.currentTarget.checked;
                            setSelected((s) => ({ ...s, [c.name]: checked }));
                          }}
                          aria-label={c.name}
                        />
                      </Table.Td>
                      <Table.Td fw={500}>{c.name}</Table.Td>
                      <Table.Td w={170}>
                        <Select
                          size="xs"
                          value={kinds[c.name]}
                          allowDeselect={false}
                          onChange={(v) => setKinds((k) => ({ ...k, [c.name]: v as Kind }))}
                          data={KINDS.map((k) => ({ value: k, label: t(`train.kind.${k}`) }))}
                        />
                      </Table.Td>
                      <Table.Td c="dimmed" fz="xs" maw={340} style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {c.examples.join(' · ')}
                      </Table.Td>
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
            </Table.ScrollContainer>
          </Stack>
        </Card>
      )}

      {target && (
        <Card withBorder>
          <Stack gap="sm">
            <Title order={5}>{t('train.step3')}</Title>
            <Group align="end" gap="md" wrap="nowrap">
              <Select
                label={t('train.algorithm')}
                w={300}
                style={{ flexShrink: 0 }}
                value={algoKey}
                allowDeselect={false}
                onChange={setAlgoKey}
                data={usable.map((a) => ({ value: a.key, label: loc(a.label) }))}
              />
              {algo && <Text size="sm" c="dimmed" pb={8}>{loc(algo.description)}</Text>}
            </Group>

            {algo && algo.params.length > 0 && (
              <ParamGroups plain params={algo.params} values={params} onChange={setParams} />
            )}

            <SimpleGrid cols={{ base: 1, sm: 2 }} spacing="md">
              <TextInput label={t('train.modelName')} value={name} onChange={(e) => setName(e.currentTarget.value)} />
              <Select
                label={t('train.group')}
                placeholder={t('train.noGroup')}
                clearable
                value={groupId}
                onChange={setGroupId}
                data={groups.map((g) => ({ value: String(g.id), label: g.name }))}
                nothingFoundMessage={t('train.noGroups')}
              />
            </SimpleGrid>

            {/* Cómo se mide el modelo: siempre a la vista, no es un detalle avanzado */}
            <Paper withBorder radius="md" p="md">
              <Stack gap="sm">
                <div>
                  <Text fw={600} size="sm">{t('train.evaluation')}</Text>
                  <Text size="xs" c="dimmed">{t('train.evaluationHint')}</Text>
                </div>
                <SimpleGrid cols={{ base: 1, sm: 2 }} spacing="lg" verticalSpacing="md">
                  <Select
                    label={t('train.metric')}
                    description={t(`metricHelp.${metric}` as I18nKey)}
                    value={metric}
                    allowDeselect={false}
                    onChange={(v) => v && setMetric(v as MetricKey)}
                    data={metricChoices.map((m) => ({ value: m, label: t(`metrics.${m}` as I18nKey) }))}
                  />
                  <Stack gap={6}>
                    <Text size="sm" fw={500}>{t('train.testSize')}: {testPct} %</Text>
                    <Slider value={testPct} onChange={setTestPct} min={5} max={50} step={5} label={(v) => `${v} %`} mt={8} />
                  </Stack>
                  <Checkbox
                    label={t('train.fixedTest')}
                    description={t('train.fixedTestHint')}
                    checked={fixedTest}
                    onChange={(e) => setFixedTest(e.currentTarget.checked)}
                  />
                  <Group align="flex-start" gap="md" wrap="nowrap">
                    <Switch
                      label={t('train.cv')}
                      description={t('train.cvHint')}
                      checked={cvOn}
                      onChange={(e) => toggleCv(e.currentTarget.checked)}
                      style={{ flex: 1 }}
                    />
                    {cvOn && (
                      <NumberInput
                        aria-label={t('train.cvFolds')}
                        w={110}
                        size="xs"
                        min={2}
                        max={20}
                        value={cvFolds}
                        onChange={(v) => setCvFolds(typeof v === 'number' ? v : 5)}
                        suffix={` ${t('train.cvFoldsSuffix')}`}
                      />
                    )}
                  </Group>
                </SimpleGrid>
              </Stack>
            </Paper>

            {/* Modo avanzado: todo dentro de un mismo marco para que se vea qué le pertenece */}
            <Paper withBorder radius="md" mt="xs"
              bg={advOn ? 'var(--mantine-color-default-hover)' : undefined}>
              <Group p="sm" justify="space-between" wrap="nowrap">
                <Switch
                  label={<Text fw={600} size="sm">{t('train.advanced')}</Text>}
                  description={t('train.advancedHint')}
                  checked={advOn}
                  onChange={(e) => toggleAdvanced(e.currentTarget.checked)}
                />
              </Group>
              <Collapse expanded={advOn}>
                <Divider />
                <Box p="md">
                  <AdvancedPanel
                    modelParams={algo?.advanced_params ?? []}
                    modelValues={modelAdv}
                    onModelChange={setModelAdv}
                    generalParams={generalParams}
                    generalValues={general}
                    onGeneralChange={setGeneral}
                    currentConfig={currentConfig}
                    onLoadPreset={loadPreset}
                  />
                </Box>
              </Collapse>
            </Paper>

            <Group>
              <Button leftSection={<IconPlayerPlay size={16} />} onClick={submit} loading={training}
                disabled={Object.keys(features).length === 0}>
                {t('train.submit')}
              </Button>
              {training && job && (
                <Button variant="default" leftSection={<IconPlayerStop size={16} />}
                  onClick={() => api.cancelJob(job.id).catch(() => undefined)}>
                  {t('train.cancel')}
                </Button>
              )}
              <Badge variant="light" color="gray">{Object.keys(features).length} {t('common.columns')}</Badge>
            </Group>
            {training && job && (
              <Stack gap={4} maw={520}>
                <Text size="xs" c="dimmed">
                  {job.state === 'queued' ? t('train.queued') : `${t('train.training')} ${Math.round(job.progress * 100)} %`}
                </Text>
                <Progress value={job.progress * 100} animated striped />
              </Stack>
            )}
          </Stack>
        </Card>
      )}

      {target && (
        <Card withBorder>
          <Stack gap="md">
            <Title order={5}>{t('train.step4')}</Title>
            {!job && !result && <Text size="sm" c="dimmed">{t('train.step4Empty')}</Text>}

            {/* Durante el entrenamiento: la curva en vivo */}
            {training && job && (
              job.points.length > 0
                ? <>
                  <LearningCurve points={job.points} xAxis={job.x_axis}
                    metric={job.task === 'classification' ? 'accuracy' : 'r2'} />
                  {job.progress >= 0.99 && <Text size="sm" c="dimmed">{t('train.step4Analyzing')}</Text>}
                </>
                : <Text size="sm" c="dimmed">{t('train.training')}</Text>
            )}

            {/* Al terminar: métricas y todo el análisis */}
            {result && (
              <>
                <Text size="sm" fw={600}>{t('train.result')}: {result.name}</Text>
                <MetricsView task={result.task} metrics={result.metrics} labelNames={result.label_names} />
                <ModelInsights model={result} />
              </>
            )}
          </Stack>
        </Card>
      )}
    </Stack>
  );
}
