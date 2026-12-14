// Conocimiento (RAG): los documentos que el modelo puede consultar, su índice
// y una prueba de búsqueda para ver qué fragmentos encontraría.
import { useEffect, useState } from 'react';
import {
  ActionIcon, Badge, Button, Card, Code, FileInput, Group, NumberInput, Paper, Progress, SimpleGrid, Slider,
  Select, Stack, Switch, Table, Text, TextInput, Title, Tooltip,
} from '@mantine/core';
import { IconDatabaseImport, IconSearch, IconTrash, IconUpload } from '@tabler/icons-react';
import {
  canEmbed, projectsApi, ragApi, type BenchStatus, type LlmModel, type LlmConfig, type Project, type RagFragment, type RagStatus,
} from '../api';
import { useI18n } from '../i18n';
import { notifyError, notifyOk } from '../notify';

export function Fragments({ fragments }: { fragments: RagFragment[] }) {
  const { t } = useI18n();
  if (!fragments.length) return <Text size="xs" c="dimmed">{t('rag.noFragments')}</Text>;
  return (
    <Stack gap={6}>
      {fragments.map((f, i) => (
        <Paper key={`${f.doc}-${f.n}`} withBorder p="xs">
          <Group gap={6} mb={4} wrap="nowrap">
            <Badge size="xs" variant="filled">[{i + 1}]</Badge>
            <Text size="xs" fw={500} lineClamp={1}>{f.doc}{f.heading ? ` · ${f.heading}` : ''}</Text>
            <Progress value={f.score * 100} w={60} size="sm" ml="auto" />
            <Text size="xs" c="dimmed">{f.score.toFixed(2)}</Text>
            {f.keyword != null && f.keyword > 0 && (
              <Tooltip label={t('rag.keywordHelp')}><Badge size="xs" variant="light" color="grape">BM25 {f.keyword.toFixed(1)}</Badge></Tooltip>
            )}
          </Group>
          <Text size="xs" c="dimmed" lineClamp={4} style={{ whiteSpace: 'pre-wrap' }}>{f.text}</Text>
        </Paper>
      ))}
    </Stack>
  );
}

export default function KnowledgeTab({ project }: { project: Project }) {
  const { t, errorText } = useI18n();
  const [st, setSt] = useState<RagStatus | null>(null);
  const [cfg, setCfg] = useState<LlmConfig | null>(null);
  const [embedModels, setEmbedModels] = useState<LlmModel[]>([]);
  const [file, setFile] = useState<File | null>(null);
  const [job, setJob] = useState<BenchStatus>({ state: 'idle' });
  const [query, setQuery] = useState('');
  const [hits, setHits] = useState<RagFragment[] | null>(null);
  const fail = (e: unknown) => notifyError(t('common.error'), errorText(e));

  const load = () => Promise.all([ragApi.status(project.slug), projectsApi.config(project.slug)])
    .then(([s, c]) => { setSt(s); setCfg(c); }).catch(fail);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { projectsApi.models().then((ms) => setEmbedModels(ms.filter(canEmbed))).catch(() => undefined); }, []);
  useEffect(() => { load(); ragApi.indexStatus(project.slug).then(setJob).catch(() => undefined); }, [project.slug]);

  const indexing = job.state === 'running';
  useEffect(() => {
    if (!indexing) return;
    const id = window.setInterval(() => ragApi.indexStatus(project.slug).then((s) => {
      setJob(s);
      if (s.state === 'done') { notifyOk(t('rag.indexed')); load(); }
      if (s.state === 'failed' && s.error) notifyError(t('common.error'), s.error.message);
    }).catch(() => undefined), 800);
    return () => window.clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [indexing]);

  const upload = async () => {
    if (!file) return;
    try {
      await ragApi.upload(project.slug, file);
      setFile(null);
      load();
    } catch (e) { fail(e); }
  };
  const saveCfg = (patch: Partial<LlmConfig>) => {
    if (!cfg) return;
    setCfg({ ...cfg, ...patch });
    projectsApi.patchConfig(project.slug, patch).then(setCfg).catch((e) => { fail(e); load(); });
  };
  const search = () => ragApi.search(project.slug, query).then(setHits).catch(fail);
  const stateColor = { indexed: 'teal', stale: 'yellow', new: 'blue' } as const;

  return (
    <Stack>
      <Text size="sm" c="dimmed">{t('rag.intro')}</Text>

      {cfg && (
        <Card withBorder>
          <SimpleGrid cols={{ base: 1, md: 3 }}>
            <Switch label={t('rag.enabled')} description={t('rag.enabledHelp')} checked={cfg.rag_enabled}
              onChange={(e) => saveCfg({ rag_enabled: e.currentTarget.checked })} />
            <NumberInput label={t('rag.topK')} description={t('rag.topKHelp')} min={1} max={12} value={cfg.rag_top_k}
              onChange={(v) => saveCfg({ rag_top_k: Number(v) || 4 })} />
            <div>
              <Text size="sm" fw={500}>{t('rag.minScore')}: {cfg.rag_min_score.toFixed(2)}</Text>
              <Text size="xs" c="dimmed" mb={6}>{t('rag.minScoreHelp')}</Text>
              <Slider min={0} max={0.9} step={0.05} value={cfg.rag_min_score}
                onChangeEnd={(v) => saveCfg({ rag_min_score: v })} />
            </div>
          </SimpleGrid>
          <Switch mt="md" label={t('rag.hybrid')} description={t('rag.hybridHelp')} checked={cfg.rag_hybrid}
            onChange={(e) => saveCfg({ rag_hybrid: e.currentTarget.checked })} />
          {/* Solo modelos de embeddings: uno de chat aquí no serviría para buscar. */}
          <Select mt="sm" label={t('rag.embedModel')} description={t('rag.embedModelHelp')} value={cfg.embed_model}
            data={[...new Set([cfg.embed_model, ...embedModels.map((m) => m.name)])]}
            allowDeselect={false} onChange={(v) => v && v !== cfg.embed_model && saveCfg({ embed_model: v })} />
        </Card>
      )}

      <Card withBorder>
        <Group justify="space-between" mb="sm">
          <Title order={6}>{t('rag.docs')}</Title>
          <Text size="xs" c="dimmed"><Code>proyectos/{project.slug}/conocimiento/</Code></Text>
        </Group>
        {st && st.docs.length > 0 ? (
          <Table mb="sm">
            <Table.Thead>
              <Table.Tr><Table.Th>{t('rag.doc')}</Table.Th><Table.Th>{t('rag.size')}</Table.Th>
                <Table.Th>{t('rag.chunks')}</Table.Th><Table.Th>{t('rag.state')}</Table.Th><Table.Th /></Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {st.docs.map((d) => (
                <Table.Tr key={d.name}>
                  <Table.Td>{d.name}</Table.Td>
                  <Table.Td>{(d.bytes / 1024).toFixed(1)} KB</Table.Td>
                  <Table.Td>{d.chunks || '—'}</Table.Td>
                  <Table.Td><Badge size="sm" variant="light" color={stateColor[d.state]}>{t(`rag.state.${d.state}`)}</Badge></Table.Td>
                  <Table.Td>
                    <Tooltip label={t('common.delete')}>
                      <ActionIcon variant="subtle" color="red" onClick={() => {
                        if (window.confirm(t('common.confirmDelete'))) ragApi.remove(project.slug, d.name).then(load).catch(fail);
                      }}><IconTrash size={16} /></ActionIcon>
                    </Tooltip>
                  </Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        ) : <Text size="sm" c="dimmed" mb="sm">{t('rag.noDocs')}</Text>}

        <Group align="flex-end">
          <FileInput style={{ flex: 1 }} label={t('rag.add')} placeholder="guia.md" accept=".md,.txt"
            value={file} onChange={setFile} clearable />
          <Button variant="default" leftSection={<IconUpload size={16} />} onClick={upload} disabled={!file}>{t('rag.upload')}</Button>
          <Button leftSection={<IconDatabaseImport size={16} />} loading={indexing}
            onClick={() => ragApi.index(project.slug).then(setJob).catch(fail)}
            disabled={!st?.docs.length}>{t('rag.index')}</Button>
        </Group>
        {indexing && (
          <Progress mt="sm" animated value={((job.done ?? 0) / (job.total || 1)) * 100} />
        )}
        {st && (
          <Text size="xs" c={st.up_to_date ? 'dimmed' : 'yellow'} mt="sm">
            {st.chunks > 0
              ? t('rag.summary', { chunks: st.chunks, dims: st.dimensions ?? 0, model: st.embed_model ?? '' })
              : t('rag.notIndexed')}
            {!st.up_to_date && st.chunks > 0 ? ` · ${t('rag.outdated')}` : ''}
          </Text>
        )}
      </Card>

      <Card withBorder>
        <Title order={6} mb="xs">{t('rag.try')}</Title>
        <Text size="xs" c="dimmed" mb="sm">{t('rag.tryHelp')}</Text>
        <Group align="flex-end" mb="sm">
          <TextInput style={{ flex: 1 }} value={query} onChange={(e) => setQuery(e.currentTarget.value)}
            placeholder={t('llm.placeholder')} onKeyDown={(e) => { if (e.key === 'Enter') search(); }} />
          <Button leftSection={<IconSearch size={16} />} onClick={search} disabled={!query.trim()}>{t('rag.search')}</Button>
        </Group>
        {hits && <Fragments fragments={hits} />}
      </Card>
    </Stack>
  );
}
