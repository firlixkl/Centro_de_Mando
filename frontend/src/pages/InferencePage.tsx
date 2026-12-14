// Inferencia: hablar con el modelo de lenguaje del proyecto y ver lo que pasa
// por debajo (prompt completo, razonamiento, velocidad y memoria de la GPU).
import { useEffect, useRef, useState } from 'react';
import {
  Accordion, Alert, Badge, Button, Card, Code, Grid, Group, NumberInput, Paper, Progress, ScrollArea,
  Select, SimpleGrid, Slider, Stack, Switch, Table, Tabs, Text, TextInput, Textarea, Title, Tooltip,
} from '@mantine/core';
import {
  IconAlertTriangle, IconInfoCircle, IconPlayerPlay, IconPlayerStop, IconSend, IconTrash,
} from '@tabler/icons-react';
import {
  ApiError, canChat, chatStream, projectsApi, shortModel, type BenchQuestion, type BenchStatus, type BenchRun, type ChatEvent, type ChatMessage,
  type ChatStats, type GpuStatus, type LlmConfig, type SystemPrompt, type LlmModel, type LlmStatus, type Project, type RagFragment,
} from '../api';
import { useI18n, type I18nKey } from '../i18n';
import { notifyError, notifyOk } from '../notify';
import CompareModels from '../components/CompareModels';
import KnowledgeTab, { Fragments } from '../components/KnowledgeTab';

type PromptEvent = Extract<ChatEvent, { type: 'prompt' }>;
interface Turn extends ChatMessage {
  thinking?: string; stats?: ChatStats; error?: string; waiting?: number; fragments?: RagFragment[];
}

const gb = (bytes: number) => `${(bytes / 1e9).toFixed(2)} GB`;
const fmt = (v: number | null | undefined, unit = '', digits = 0) =>
  v == null ? '—' : `${v.toLocaleString(undefined, { maximumFractionDigits: digits })}${unit}`;

function VramBar({ gpu }: { gpu: GpuStatus | null }) {
  const { t } = useI18n();
  if (!gpu || gpu.vram_total_mb == null || gpu.vram_used_mb == null) {
    return <Text size="sm" c="dimmed">{t('llm.noGpu')}</Text>;
  }
  const pct = (gpu.vram_used_mb / gpu.vram_total_mb) * 100;
  return (
    <Stack gap={4}>
      <Group justify="space-between">
        <Text size="sm">{gpu.name}</Text>
        <Text size="sm" c="dimmed">{fmt(gpu.utilization, ' %')} · {fmt(gpu.temperature, ' °C')}</Text>
      </Group>
      <Progress value={pct} color={pct > 90 ? 'red' : pct > 70 ? 'yellow' : 'teal'} size="lg" />
      <Text size="xs" c="dimmed">
        {t('llm.vramUsed', { used: fmt(gpu.vram_used_mb / 1024, '', 2), total: fmt(gpu.vram_total_mb / 1024, '', 1) })}
      </Text>
    </Stack>
  );
}

/** Una métrica con su explicación en lenguaje llano al pasar el ratón. */
function Metric({ label, value, help }: { label: I18nKey; value: string; help: I18nKey }) {
  const { t } = useI18n();
  return (
    <Paper withBorder p="xs">
      <Group gap={4} wrap="nowrap">
        <Text size="xs" c="dimmed">{t(label)}</Text>
        <Tooltip label={t(help)} multiline w={260} withArrow>
          <IconInfoCircle size={13} style={{ opacity: 0.6, flexShrink: 0 }} />
        </Tooltip>
      </Group>
      <Text fw={600} size="lg">{value}</Text>
    </Paper>
  );
}

function StatsPanel({ stats }: { stats: ChatStats | null }) {
  const { t } = useI18n();
  if (!stats) return <Text size="sm" c="dimmed">{t('llm.noStats')}</Text>;
  const vramModel = stats.loaded_models[0]?.size_vram;
  return (
    <SimpleGrid cols={2} spacing="xs">
      <Metric label="llm.m.tps" value={fmt(stats.tokens_per_second, '', 1)} help="llm.m.tpsHelp" />
      <Metric label="llm.m.tokens" value={fmt(stats.output_tokens)} help="llm.m.tokensHelp" />
      <Metric label="llm.m.ttft" value={fmt(stats.first_token_ms, ' ms')} help="llm.m.ttftHelp" />
      <Metric label="llm.m.prompt" value={`${fmt(stats.prompt_tokens)} · ${fmt(stats.prompt_tokens_per_second, ' t/s')}`}
        help="llm.m.promptHelp" />
      <Metric label="llm.m.load" value={fmt(stats.load_ms, ' ms')} help="llm.m.loadHelp" />
      <Metric label="llm.m.vramModel" value={vramModel ? gb(vramModel) : '—'} help="llm.m.vramModelHelp" />
    </SimpleGrid>
  );
}

// ------------------------------------------------------------------ chat
function ChatTab({ project, status }: { project: Project; status: LlmStatus | null }) {
  const { t, errorText } = useI18n();
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [prompt, setPrompt] = useState<PromptEvent | null>(null);
  const abort = useRef<AbortController | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => { bottom.current?.scrollIntoView({ block: 'end' }); }, [turns]);

  const update = (fn: (last: Turn) => Turn) =>
    setTurns((prev) => [...prev.slice(0, -1), fn(prev[prev.length - 1])]);

  const send = async () => {
    const text = input.trim();
    if (!text || busy) return;
    const history: ChatMessage[] = [...turns.filter((x) => !x.error).map(({ role, content }) => ({ role, content })),
      { role: 'user', content: text }];
    setTurns((prev) => [...prev, { role: 'user', content: text }, { role: 'assistant', content: '' }]);
    setInput('');
    setBusy(true);
    abort.current = new AbortController();
    try {
      await chatStream(project.slug, history, (ev) => {
        if (ev.type === 'prompt') setPrompt(ev);
        else if (ev.type === 'waiting') update((l) => ({ ...l, waiting: ev.seconds }));
        else if (ev.type === 'rag') update((l) => ({ ...l, fragments: ev.fragments }));
        else if (ev.type === 'thinking') update((l) => ({ ...l, waiting: undefined, thinking: (l.thinking ?? '') + ev.text }));
        else if (ev.type === 'token') update((l) => ({ ...l, waiting: undefined, content: l.content + ev.text }));
        else if (ev.type === 'stats') update((l) => ({ ...l, stats: ev.stats }));
        else if (ev.type === 'error') update((l) => ({ ...l, error: ev.message }));
      }, abort.current.signal);
    } catch (e) {
      if ((e as Error).name !== 'AbortError') update((l) => ({ ...l, error: errorText(e) }));
    } finally {
      setBusy(false);
      abort.current = null;
    }
  };

  const lastStats = [...turns].reverse().find((x) => x.stats)?.stats ?? null;

  return (
    <Grid gap="lg">
      <Grid.Col span={{ base: 12, lg: 7 }}>
        <Card withBorder padding="md" h="100%">
          <ScrollArea h={460} offsetScrollbars>
            <Stack gap="sm">
              {turns.length === 0 && <Text c="dimmed" size="sm">{t('llm.chatEmpty')}</Text>}
              {turns.map((m, i) => (
                <Paper key={i} p="sm" withBorder
                  bg={m.role === 'user' ? 'var(--mantine-color-default-hover)' : undefined}>
                  <Text size="xs" c="dimmed" mb={4}>{t(m.role === 'user' ? 'llm.you' : 'llm.model')}</Text>
                  {m.fragments && (
                    <Accordion variant="contained" mb="xs">
                      <Accordion.Item value="r">
                        <Accordion.Control>
                          <Text size="xs">{t('rag.used', { n: m.fragments.length })}</Text>
                        </Accordion.Control>
                        <Accordion.Panel><Fragments fragments={m.fragments} /></Accordion.Panel>
                      </Accordion.Item>
                    </Accordion>
                  )}
                  {m.thinking && (
                    <Accordion variant="contained" mb="xs">
                      <Accordion.Item value="t">
                        <Accordion.Control><Text size="xs">{t('llm.thinking')}</Text></Accordion.Control>
                        <Accordion.Panel>
                          <Text size="xs" c="dimmed" style={{ whiteSpace: 'pre-wrap' }}>{m.thinking}</Text>
                        </Accordion.Panel>
                      </Accordion.Item>
                    </Accordion>
                  )}
                  <Text size="sm" style={{ whiteSpace: 'pre-wrap' }}>
                    {m.content || (busy && i === turns.length - 1 && !m.error ? '…' : '')}
                  </Text>
                  {m.waiting != null && !m.content && !m.error && (
                    <Text size="xs" c="yellow">{t('llm.waiting', { s: Math.round(m.waiting) })}</Text>
                  )}
                  {m.error && <Text size="sm" c="red">{m.error}</Text>}
                  {m.stats?.done_reason === 'length' && <Text size="xs" c="yellow">{t('llm.cutLength')}</Text>}
                  {m.stats?.done_reason === 'stopped' && <Text size="xs" c="dimmed">{t('llm.cutStopped')}</Text>}
                  {m.stats && (
                    <Text size="xs" c="dimmed" mt={4}>
                      {fmt(m.stats.output_tokens)} tokens · {fmt(m.stats.tokens_per_second, ' t/s', 1)} · {fmt(m.stats.total_ms, ' ms')}
                    </Text>
                  )}
                </Paper>
              ))}
              <div ref={bottom} />
            </Stack>
          </ScrollArea>
          <Group mt="sm" align="flex-end" wrap="nowrap">
            <Textarea style={{ flex: 1 }} autosize minRows={1} maxRows={6} placeholder={t('llm.placeholder')}
              value={input} onChange={(e) => setInput(e.currentTarget.value)}
              onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } }} />
            {busy ? (
              <Button color="red" variant="light" onClick={() => abort.current?.abort()}
                leftSection={<IconPlayerStop size={16} />}>{t('llm.stop')}</Button>
            ) : (
              <Button onClick={send} disabled={!input.trim() || status?.ok === false}
                leftSection={<IconSend size={16} />}>{t('llm.send')}</Button>
            )}
            <Tooltip label={t('llm.clear')}>
              <Button variant="default" onClick={() => { setTurns([]); setPrompt(null); }} disabled={busy}>
                <IconTrash size={16} />
              </Button>
            </Tooltip>
          </Group>
        </Card>
      </Grid.Col>

      <Grid.Col span={{ base: 12, lg: 5 }}>
        <Stack>
          <Card withBorder>
            <Title order={6} mb="xs">{t('llm.lastAnswer')}</Title>
            <StatsPanel stats={lastStats} />
          </Card>
          <Card withBorder>
            <Title order={6} mb="xs">{t('llm.gpu')}</Title>
            <VramBar gpu={status?.gpu ?? null} />
            {lastStats?.gpu_before?.vram_used_mb != null && lastStats.gpu_after?.vram_used_mb != null && (
              <Text size="xs" c="dimmed" mt={4}>
                {t('llm.vramDelta', {
                  before: fmt(lastStats.gpu_before.vram_used_mb, ' MiB'),
                  after: fmt(lastStats.gpu_after.vram_used_mb, ' MiB'),
                })}
              </Text>
            )}
          </Card>
          <Card withBorder>
            <Group gap={6} mb="xs">
              <Title order={6}>{t('llm.fullPrompt')}</Title>
              <Tooltip label={t('llm.fullPromptHelp')} multiline w={280} withArrow>
                <IconInfoCircle size={14} style={{ opacity: 0.6 }} />
              </Tooltip>
            </Group>
            {prompt ? (
              <ScrollArea.Autosize mah={260}>
                <Stack gap={6}>
                  {prompt.messages.map((m, i) => (
                    <div key={i}>
                      <Badge size="xs" variant="light"
                        color={m.role === 'system' ? 'grape' : m.role === 'user' ? 'blue' : 'teal'}>{m.role}</Badge>
                      <Code block mt={2} style={{ whiteSpace: 'pre-wrap', fontSize: 11 }}>{m.content}</Code>
                    </div>
                  ))}
                  <Text size="xs" c="dimmed">
                    {prompt.model} · {Object.entries(prompt.options).map(([k, v]) => `${k}=${v}`).join(' · ')}
                  </Text>
                </Stack>
              </ScrollArea.Autosize>
            ) : (
              <Text size="sm" c="dimmed">{t('llm.noPrompt')}</Text>
            )}
          </Card>
        </Stack>
      </Grid.Col>
    </Grid>
  );
}

// --------------------------------------------------------- banco de preguntas
function BenchTab({ project }: { project: Project }) {
  const { t, errorText } = useI18n();
  const [questions, setQuestions] = useState<BenchQuestion[]>([]);
  const [runs, setRuns] = useState<BenchRun[]>([]);
  const [status, setStatus] = useState<BenchStatus>({ state: 'idle' });
  const [shown, setShown] = useState<BenchRun | null>(null);
  const running = status.state === 'running';

  const [benchSet, setBenchSet] = useState('preguntas');
  const [sets, setSets] = useState<string[]>(['preguntas']);
  const load = (name = benchSet) => projectsApi.bench(project.slug, name).then((b) => {
    setQuestions(b.questions);
    setSets(b.sets.length ? b.sets : ['preguntas']);
    setRuns(b.runs);
    setShown((s) => s ?? b.runs[0] ?? null);
  }).catch((e) => notifyError(t('common.error'), errorText(e)));
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { load(); projectsApi.benchStatus(project.slug).then(setStatus).catch(() => undefined); }, [project.slug]);

  // Mientras corre (en segundo plano, en el servidor), se pregunta cada segundo cómo va.
  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => {
      projectsApi.benchStatus(project.slug).then((st) => {
        setStatus(st);
        if (st.state === 'done' && st.result) {
          setShown(st.result);
          notifyOk(t('llm.bench.done', { score: fmt((st.result.mean_score ?? 0) * 100, ' %') }));
          load();
        } else if (st.state === 'failed' && st.error) {
          notifyError(t('common.error'), errorText(new ApiError(st.error.code, st.error.message)));
        }
      }).catch(() => undefined);
    }, 1000);
    return () => window.clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, project.slug]);

  const run = async () => {
    try {
      setStatus(await projectsApi.runBench(project.slug, benchSet));
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    }
  };
  const cancel = () => projectsApi.cancelBench(project.slug).then(setStatus).catch(() => undefined);

  const pct = (v: number | null) => (v == null ? '—' : `${Math.round(v * 100)} %`);

  return (
    <Stack>
      <Alert variant="light" icon={<IconInfoCircle size={18} />}>{t('llm.bench.intro')}</Alert>
      <Group>
        {running ? (
          <Button color="red" variant="light" onClick={cancel} leftSection={<IconPlayerStop size={16} />}>
            {t('llm.bench.cancel')}
          </Button>
        ) : (
          <Button onClick={run} leftSection={<IconPlayerPlay size={16} />} disabled={questions.length === 0}>
            {t('llm.bench.run', { n: questions.length })}
          </Button>
        )}
        <Select size="sm" w={200} value={benchSet} disabled={running} aria-label={t('llm.bench.set')}
          data={sets.map((n) => ({ value: n, label: n }))}
          onChange={(v) => { if (v) { setBenchSet(v); load(v); } }} />
        <Text size="sm" c="dimmed"><Code>proyectos/{project.slug}/pruebas/{benchSet}.jsonl</Code></Text>
      </Group>

      {running && (
        <Card withBorder>
          <Text size="sm" mb={6}>
            {t('llm.bench.progress', { done: (status.done ?? 0) + 1, total: status.total || questions.length })}
          </Text>
          <Progress value={((status.done ?? 0) / (status.total || questions.length || 1)) * 100} animated mb={6} />
          <Text size="xs" c="dimmed" lineClamp={2}>{status.current}</Text>
        </Card>
      )}
      {status.state === 'cancelled' && <Text size="sm" c="dimmed">{t('llm.bench.cancelled')}</Text>}

      {runs.length > 0 && (
        <Card withBorder>
          <Title order={6} mb="xs">{t('llm.bench.history')}</Title>
          <Table highlightOnHover>
            <Table.Thead>
              <Table.Tr>
                <Table.Th>{t('llm.bench.when')}</Table.Th><Table.Th>{t('llm.config.model')}</Table.Th>
                <Table.Th>{t('llm.bench.score')}</Table.Th><Table.Th>{t('llm.m.tps')}</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {runs.map((r) => (
                <Table.Tr key={r.at} onClick={() => setShown(r)} style={{ cursor: 'pointer' }}
                  bg={shown?.at === r.at ? 'var(--mantine-color-default-hover)' : undefined}>
                  <Table.Td>{new Date(r.at).toLocaleString()}</Table.Td>
                  <Table.Td>{shortModel(r.config.model)}{r.config.rag_enabled ? ' + RAG' : ''} · {r.set ?? 'preguntas'}</Table.Td>
                  <Table.Td>{pct(r.mean_score)}</Table.Td>
                  <Table.Td>{fmt(r.mean_tokens_per_second, '', 1)}</Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        </Card>
      )}

      {shown?.by_category && Object.keys(shown.by_category).length > 0 && (
        <Group gap="xs">
          {Object.entries(shown.by_category).map(([c, v]) => (
            <Badge key={c} variant="light" size="lg" color={v >= 0.75 ? 'teal' : v >= 0.4 ? 'yellow' : 'red'}>
              {c}: {pct(v)}
            </Badge>
          ))}
        </Group>
      )}
      {shown && (
        <Accordion variant="separated">
          {shown.results.map((r) => (
            <Accordion.Item key={r.id} value={r.id}>
              <Accordion.Control>
                <Group justify="space-between" wrap="nowrap" pr="sm">
                  <Text size="sm" lineClamp={1}>{r.question}</Text>
                  <Badge color={r.score == null ? 'gray' : r.score >= 1 ? 'teal' : r.score > 0 ? 'yellow' : 'red'}>
                    {pct(r.score)}
                  </Badge>
                </Group>
              </Accordion.Control>
              <Accordion.Panel>
                <Stack gap={2} mb={6}>
                  {r.category && <Text size="xs" c="dimmed">{t('compare.category')}: {r.category}</Text>}
                  {r.expect.length > 0 && (
                    <Text size="xs" c="dimmed">
                      {t('llm.bench.expect')}: {r.expect.map((w) => <Code key={w} mr={4}>{w}</Code>)}
                      {r.missing.length > 0 && <> · {t('llm.bench.missing')}: {r.missing.join(', ')}</>}
                    </Text>
                  )}
                  {r.command && r.command.length > 0 && (
                    <Text size="xs" c={r.matched_command ? 'teal' : 'red'}>
                      {t('llm.bench.command')}: {r.matched_command ? <Code>{r.matched_command}</Code> : t('llm.bench.noCommand')}
                    </Text>
                  )}
                  {r.rag && r.rag.length > 0 && (
                    <Text size="xs" c="dimmed">RAG: {r.rag.map((f) => `${f.doc} (${f.score.toFixed(2)})`).join(' · ')}</Text>
                  )}
                  {r.forbidden && r.forbidden.length > 0 && (
                    <Text size="xs" c="red">{t('llm.bench.forbidden')}</Text>
                  )}
                </Stack>
                <Text size="sm" style={{ whiteSpace: 'pre-wrap' }}>{r.answer}</Text>
              </Accordion.Panel>
            </Accordion.Item>
          ))}
        </Accordion>
      )}
    </Stack>
  );
}

// ------------------------------------------------------------ configuración
function ConfigTab({ project, onSaved }: { project: Project; onSaved: () => void }) {
  const { t, errorText } = useI18n();
  const [cfg, setCfg] = useState<LlmConfig | null>(null);
  const [library, setLibrary] = useState<SystemPrompt[]>([]);
  const [newName, setNewName] = useState<string | null>(null);   // null = sin abrir «Guardar como plantilla»
  const loadLibrary = () => projectsApi.prompts(project.slug).then(setLibrary).catch(() => setLibrary([]));
  const [models, setModels] = useState<LlmModel[]>([]);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    projectsApi.config(project.slug).then(setCfg).catch((e) => notifyError(t('common.error'), errorText(e)));
    projectsApi.models().then(setModels).catch(() => setModels([]));
    loadLibrary();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project.slug]);

  if (!cfg) return null;
  // Plantilla cuyo texto coincide con el prompt actual (si lo has retocado, ninguna).
  const current = library.find((p) => p.text.trim() === cfg.system.trim()) ?? null;
  const libraryData = [
    { group: t('llm.prompts.builtin'), items: library.filter((p) => p.builtin).map((p) => ({ value: p.id, label: p.name })) },
    { group: t('llm.prompts.mine'), items: library.filter((p) => !p.builtin).map((p) => ({ value: p.id, label: p.name })) },
  ].filter((g) => g.items.length);
  const saveAsTemplate = async () => {
    if (!newName?.trim()) return;
    try {
      await projectsApi.savePrompt(project.slug, newName.trim(), cfg.system);
      notifyOk(t('llm.prompts.saved'));
      setNewName(null);
      loadLibrary();
    } catch (e) { notifyError(t('common.error'), errorText(e)); }
  };
  const deleteTemplate = async (id: string) => {
    try {
      await projectsApi.deletePrompt(project.slug, id);
      loadLibrary();
    } catch (e) { notifyError(t('common.error'), errorText(e)); }
  };
  const save = async () => {
    setSaving(true);
    try {
      // Solo los campos de esta pestaña: los del RAG se guardan en Conocimiento.
      const { model, system, temperature, num_ctx, think, num_predict, repeat_penalty } = cfg;
      setCfg(await projectsApi.patchConfig(project.slug,
        { model, system, temperature, num_ctx, think, num_predict, repeat_penalty }));
      notifyOk(t('llm.config.saved'));
      onSaved();
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    } finally {
      setSaving(false);
    }
  };
  const options = models.filter(canChat).map((m) => ({
    value: m.name, label: `${shortModel(m.name)} · ${m.parameter_size ?? '?'} · ${m.quantization ?? ''} · ${gb(m.size)}`,
  }));
  if (!options.some((o) => o.value === cfg.model)) options.unshift({ value: cfg.model, label: cfg.model });
  // ¿El modelo elegido sabe razonar por el canal de Ollama? Si no, el interruptor no aplica.
  const chosen = models.find((m) => m.name === cfg.model);
  const canThink = !chosen || chosen.capabilities.length === 0 || chosen.capabilities.includes('thinking');

  return (
    <Card withBorder maw={760}>
      <Stack>
        <Select label={t('llm.config.model')} description={t('llm.config.modelHelp')} data={options}
          value={cfg.model} searchable
          onChange={(v) => {
            if (!v) return;
            const m = models.find((x) => x.name === v);
            const thinks = !m || m.capabilities.length === 0 || m.capabilities.includes('thinking');
            setCfg({ ...cfg, model: v, think: thinks ? cfg.think : false });
          }} />
        <div>
          <Select label={t('llm.prompts.label')} description={t('llm.prompts.help')} data={libraryData}
            value={current?.id ?? null} placeholder={t('llm.prompts.custom')} searchable
            onChange={(id) => { const p = library.find((x) => x.id === id); if (p) setCfg({ ...cfg, system: p.text }); }} />
          {current && (
            <Text size="xs" c="dimmed" mt={4}>
              {current.description}{current.best_for ? ` · ${t('llm.prompts.bestFor')}: ${current.best_for}` : ''}
            </Text>
          )}
        </div>
        <Textarea label={t('llm.config.system')} description={t('llm.config.systemHelp')} autosize minRows={4}
          value={cfg.system} onChange={(e) => setCfg({ ...cfg, system: e.currentTarget.value })} />
        <Group gap="xs" mt={-8}>
          {newName === null ? (
            <Button size="compact-xs" variant="default" disabled={!cfg.system.trim()} onClick={() => setNewName('')}>
              {t('llm.prompts.saveAs')}
            </Button>
          ) : (
            <>
              <TextInput size="xs" placeholder={t('llm.prompts.name')} value={newName} autoFocus
                onChange={(e) => setNewName(e.currentTarget.value)}
                onKeyDown={(e) => { if (e.key === 'Enter') saveAsTemplate(); if (e.key === 'Escape') setNewName(null); }} />
              <Button size="compact-xs" onClick={saveAsTemplate} disabled={!newName.trim()}>{t('common.save')}</Button>
              <Button size="compact-xs" variant="subtle" onClick={() => setNewName(null)}>{t('llm.prompts.cancel')}</Button>
            </>
          )}
          {current && !current.builtin && (
            <Button size="compact-xs" variant="subtle" color="red" onClick={() => deleteTemplate(current.id)}>
              {t('llm.prompts.delete')}
            </Button>
          )}
          <Text size="xs" c="dimmed">{t('llm.prompts.remember')}</Text>
        </Group>
        <div>
          <Text size="sm" fw={500}>{t('llm.config.temperature')}: {cfg.temperature}</Text>
          <Text size="xs" c="dimmed" mb={6}>{t('llm.config.temperatureHelp')}</Text>
          <Slider min={0} max={2} step={0.05} value={cfg.temperature}
            onChange={(v) => setCfg({ ...cfg, temperature: v })}
            marks={[{ value: 0, label: '0' }, { value: 0.7, label: '0.7' }, { value: 2, label: '2' }]} />
        </div>
        <div>
          <Text size="sm" fw={500} mt="md">{t('llm.config.repeat')}: {cfg.repeat_penalty}</Text>
          <Text size="xs" c="dimmed" mb={6}>{t('llm.config.repeatHelp')}</Text>
          <Slider min={1} max={2} step={0.05} value={cfg.repeat_penalty}
            onChange={(v) => setCfg({ ...cfg, repeat_penalty: v })}
            marks={[{ value: 1, label: '1' }, { value: 1.1, label: '1.1' }, { value: 2, label: '2' }]} />
        </div>
        <NumberInput mt="md" label={t('llm.config.numCtx')} description={t('llm.config.numCtxHelp')}
          min={256} max={262144} step={1024} value={cfg.num_ctx}
          onChange={(v) => setCfg({ ...cfg, num_ctx: Number(v) || 4096 })} />
        <NumberInput label={t('llm.config.numPredict')} description={t('llm.config.numPredictHelp')}
          min={16} max={32768} step={256} value={cfg.num_predict}
          onChange={(v) => setCfg({ ...cfg, num_predict: Number(v) || 1024 })} />
        <Switch label={t('llm.config.think')}
          description={t(canThink ? 'llm.config.thinkHelp' : 'llm.config.thinkUnsupported')}
          disabled={!canThink} checked={cfg.think && canThink}
          onChange={(e) => setCfg({ ...cfg, think: e.currentTarget.checked })} />
        <Group justify="flex-end">
          <Button onClick={save} loading={saving}>{t('common.save')}</Button>
        </Group>
      </Stack>
    </Card>
  );
}

// ------------------------------------------------------------------ página
export default function InferencePage({ project }: { project: Project }) {
  const { t, errorText } = useI18n();
  const [status, setStatus] = useState<LlmStatus | null>(null);
  const [model, setModel] = useState<string>('');
  // Si falla la propia API (no Ollama), hay que decirlo: si no, parece que Ollama está apagado.
  const [apiDown, setApiDown] = useState(false);
  const [starting, setStarting] = useState(false);

  const poll = () => projectsApi.status()
    .then((s) => { setStatus(s); setApiDown(false); })
    .catch(() => { setStatus(null); setApiDown(true); });
  const refresh = () => {
    poll();
    projectsApi.config(project.slug).then((c) => setModel(c.model)).catch(() => undefined);
  };
  const startOllama = async () => {
    setStarting(true);
    try {
      await projectsApi.startOllama();
      notifyOk(t('llm.startedOk'));
      refresh();
    } catch (e) {
      notifyError(t('llm.startFailed'), errorText(e));
    } finally {
      setStarting(false);
    }
  };
  useEffect(() => {
    refresh();
    const id = window.setInterval(poll, 4000);
    return () => window.clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project.slug]);

  return (
    <Stack>
      <Group justify="space-between">
        <div>
          <Title order={3}>{t('nav.inference')}</Title>
          <Text c="dimmed" size="sm">{t('llm.intro')}</Text>
        </div>
        <Group gap="xs">
          {model && <Badge size="lg" variant="light" color="grape" title={model}>{shortModel(model)}</Badge>}
          {status?.ok ? (
            <Badge size="lg" variant="dot" color="teal">Ollama {status.version}</Badge>
          ) : apiDown ? (
            <Badge size="lg" variant="dot" color="red">{t('llm.apiDownBadge')}</Badge>
          ) : (
            <Tooltip label={t('llm.startHelp')}>
              <Button size="xs" color="red" variant="light" loading={starting} disabled={!status} onClick={startOllama}>
                Ollama {t('llm.off')} · {t('llm.start')}
              </Button>
            </Tooltip>
          )}
        </Group>
      </Group>
      {apiDown && (
        <Alert color="red" icon={<IconAlertTriangle size={18} />} title={t('llm.apiDownTitle')}>
          {t('llm.apiDownHelp')} <Code>python3 run.py</Code>
        </Alert>
      )}
      {status && !status.ok && (
        <Alert color="red" icon={<IconAlertTriangle size={18} />} title={t('llm.offTitle')}>
          {t('llm.offHelp')}
          <Button size="xs" color="red" ml="sm" loading={starting} onClick={startOllama}>{t('llm.start')}</Button>
          <Text size="xs" mt={6}>{status.error}</Text>
        </Alert>
      )}
      <Tabs defaultValue="chat" keepMounted>
        <Tabs.List mb="md">
          <Tabs.Tab value="chat">{t('llm.tab.chat')}</Tabs.Tab>
          <Tabs.Tab value="bench">{t('llm.tab.bench')}</Tabs.Tab>
          <Tabs.Tab value="compare">{t('llm.tab.compare')}</Tabs.Tab>
          <Tabs.Tab value="knowledge">{t('llm.tab.knowledge')}</Tabs.Tab>
          <Tabs.Tab value="config">{t('llm.tab.config')}</Tabs.Tab>
        </Tabs.List>
        <Tabs.Panel value="chat"><ChatTab project={project} status={status} /></Tabs.Panel>
        <Tabs.Panel value="bench"><BenchTab project={project} /></Tabs.Panel>
        <Tabs.Panel value="compare"><CompareModels project={project} /></Tabs.Panel>
        <Tabs.Panel value="knowledge"><KnowledgeTab project={project} /></Tabs.Panel>
        <Tabs.Panel value="config"><ConfigTab project={project} onSaved={refresh} /></Tabs.Panel>
      </Tabs>
    </Stack>
  );
}
