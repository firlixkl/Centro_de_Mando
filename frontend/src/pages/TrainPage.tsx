// Entrenar: dataset -> objetivo y tipo de problema -> columnas -> algoritmo y parámetros.
import { useEffect, useMemo, useState } from 'react';
import {
  Badge, Button, Card, Checkbox, Group, SegmentedControl, Select, SimpleGrid, Slider, Stack,
  Table, Text, TextInput, Title,
} from '@mantine/core';
import { IconPlayerPlay } from '@tabler/icons-react';
import {
  api, type Algorithm, type ColumnProfile, type Dataset, type Kind, type Model, type Task,
} from '../api';
import { useI18n } from '../i18n';
import { notifyError, notifyOk } from '../notify';
import MetricsView from '../components/MetricsView';
import ParamField from '../components/ParamField';

const KINDS: Kind[] = ['numeric', 'categorical', 'text'];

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
  const [training, setTraining] = useState(false);
  const [result, setResult] = useState<Model | null>(null);

  useEffect(() => {
    Promise.all([api.datasets(), api.algorithms()])
      .then(([ds, al]) => {
        setDatasets(ds);
        setAlgorithms(al);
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

  const usable = useMemo(() => algorithms.filter((a) => a.tasks.includes(task)), [algorithms, task]);
  const algo = usable.find((a) => a.key === algoKey);

  // Si el algoritmo elegido no vale para la tarea, se pasa al primero que sí.
  useEffect(() => {
    if (!usable.some((a) => a.key === algoKey)) setAlgoKey(usable[0]?.key ?? null);
  }, [usable, algoKey]);

  useEffect(() => {
    setParams(Object.fromEntries((algo?.params ?? []).map((p) => [p.name, p.default])));
  }, [algo]);

  const features = Object.fromEntries(
    profile.filter((c) => c.name !== target && selected[c.name]).map((c) => [c.name, kinds[c.name]]),
  ) as Record<string, Kind>;

  const submit = async () => {
    if (datasetId == null || !target || !algo) return;
    setTraining(true);
    setResult(null);
    try {
      const model = await api.train({
        dataset_id: datasetId, target, task, algorithm: algo.key, features, params,
        test_size: testPct / 100, name: name.trim() || undefined,
      });
      setResult(model);
      notifyOk(t('train.done'));
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    } finally {
      setTraining(false);
    }
  };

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
            <Select
              label={t('train.algorithm')}
              w={300}
              value={algoKey}
              allowDeselect={false}
              onChange={setAlgoKey}
              data={usable.map((a) => ({ value: a.key, label: loc(a.label) }))}
            />
            {algo && <Text size="sm" c="dimmed">{loc(algo.description)}</Text>}
            <SimpleGrid cols={{ base: 1, sm: 2, md: 3 }}>
              {algo?.params.map((p) => (
                <ParamField key={p.name} param={p} value={params[p.name]}
                  onChange={(v) => setParams((s) => ({ ...s, [p.name]: v }))} />
              ))}
            </SimpleGrid>
            <Stack gap={4} maw={420}>
              <Text size="sm" fw={500}>{t('train.testSize')}: {testPct} %</Text>
              <Slider value={testPct} onChange={setTestPct} min={5} max={50} step={5} label={(v) => `${v} %`} />
            </Stack>
            <TextInput label={t('train.modelName')} w={300} value={name} onChange={(e) => setName(e.currentTarget.value)} />
            <Group>
              <Button leftSection={<IconPlayerPlay size={16} />} onClick={submit} loading={training}
                disabled={Object.keys(features).length === 0}>
                {training ? t('train.training') : t('train.submit')}
              </Button>
              <Badge variant="light" color="gray">{Object.keys(features).length} {t('common.columns')}</Badge>
            </Group>
          </Stack>
        </Card>
      )}

      {result && (
        <Card withBorder>
          <Stack gap="sm">
            <Title order={5}>{t('train.result')}: {result.name}</Title>
            <MetricsView task={result.task} metrics={result.metrics} />
          </Stack>
        </Card>
      )}
    </Stack>
  );
}
