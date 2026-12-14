// Comparar modelos lado a lado: la misma pregunta a dos modelos (con el mismo
// prompt de sistema y parámetros) y dos pasadas del banco enfrentadas por categoría.
import { useEffect, useState } from 'react';
import {
  Badge, Button, Card, Group, Paper, Select, SimpleGrid, Stack, Table, Text, Textarea, Title,
} from '@mantine/core';
import { IconArrowsLeftRight } from '@tabler/icons-react';
import {
  canChat, chatStream, projectsApi, shortModel, type BenchRun, type ChatStats, type LlmModel, type Project,
} from '../api';
import { useI18n } from '../i18n';

interface Side { model: string; answer: string; thinking: string; stats: ChatStats | null; error: string; waiting: boolean }
const empty = (model: string): Side => ({ model, answer: '', thinking: '', stats: null, error: '', waiting: false });
const pct = (v: number | null | undefined) => (v == null ? '—' : `${Math.round(v * 100)} %`);
const runLabel = (r: BenchRun) => `${r.set ?? 'preguntas'} · ${shortModel(r.config.model)}${r.config.rag_enabled ? ' + RAG' : ''} · ${new Date(r.at).toLocaleString()} · ${pct(r.mean_score)}`;

function Answer({ side }: { side: Side }) {
  const { t } = useI18n();
  return (
    <Paper withBorder p="sm" h="100%">
      <Badge variant="light" color="grape" mb="xs" title={side.model}>{shortModel(side.model)}</Badge>
      {side.waiting && !side.answer && <Text size="xs" c="yellow">{t('compare.waiting')}</Text>}
      {side.thinking && <Text size="xs" c="dimmed" mb="xs" lineClamp={4} style={{ whiteSpace: 'pre-wrap' }}>{side.thinking}</Text>}
      <Text size="sm" style={{ whiteSpace: 'pre-wrap' }}>{side.answer}</Text>
      {side.error && <Text size="sm" c="red">{side.error}</Text>}
      {side.stats && (
        <Text size="xs" c="dimmed" mt="xs">
          {side.stats.output_tokens} tokens · {side.stats.tokens_per_second} t/s · {t('llm.m.ttft')} {side.stats.first_token_ms} ms
          {side.stats.done_reason === 'length' ? ` · ${t('llm.cutLength')}` : ''}
        </Text>
      )}
    </Paper>
  );
}

export default function CompareModels({ project }: { project: Project }) {
  const { t, errorText } = useI18n();
  const [models, setModels] = useState<LlmModel[]>([]);
  const [a, setA] = useState<string | null>(null);
  const [b, setB] = useState<string | null>(null);
  const [question, setQuestion] = useState('');
  const [sides, setSides] = useState<[Side, Side] | null>(null);
  const [busy, setBusy] = useState(false);
  const [runs, setRuns] = useState<BenchRun[]>([]);
  const [ra, setRa] = useState<string | null>(null);
  const [rb, setRb] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([projectsApi.models(), projectsApi.config(project.slug), projectsApi.bench(project.slug)])
      .then(([ms, cfg, bench]) => {
        const chat = ms.filter(canChat);   // los de embeddings no saben responder
        setModels(chat);
        setA(cfg.model);
        setB(chat.find((m) => m.name !== cfg.model)?.name ?? null);
        setRuns(bench.runs);
        // Por defecto: la última pasada y otra del MISMO banco (si no, la comparación no vale),
        // a ser posible de otro modelo o con el RAG cambiado.
        const first = bench.runs[0];
        const same = bench.runs.slice(1).filter((r) => first && (r.set ?? 'preguntas') === (first.set ?? 'preguntas'));
        const other = same.find((r) => r.config.model !== first.config.model
          || !!r.config.rag_enabled !== !!first.config.rag_enabled) ?? same[0] ?? bench.runs[1];
        setRa(first?.file ?? null);
        setRb(other?.file ?? null);
      })
      .catch(() => undefined);
  }, [project.slug]);

  const ask = async () => {
    if (!a || !b || !question.trim()) return;
    const state: [Side, Side] = [empty(a), empty(b)];
    setSides([...state]);
    setBusy(true);
    // Uno detrás de otro: Ollama atiende las peticiones de una en una, y así los
    // tiempos de cada modelo no se mezclan.
    for (const i of [0, 1] as const) {
      const set = (fn: (s: Side) => Side) => {
        state[i] = fn(state[i]);
        setSides([state[0], state[1]]);
      };
      try {
        await chatStream(project.slug, [{ role: 'user', content: question.trim() }], (ev) => {
          if (ev.type === 'waiting') set((s) => ({ ...s, waiting: true }));
          else if (ev.type === 'token') set((s) => ({ ...s, answer: s.answer + ev.text }));
          else if (ev.type === 'thinking') set((s) => ({ ...s, thinking: s.thinking + ev.text }));
          else if (ev.type === 'stats') set((s) => ({ ...s, stats: ev.stats }));
          else if (ev.type === 'error') set((s) => ({ ...s, error: ev.message }));
        }, undefined, state[i].model);
      } catch (e) {
        set((s) => ({ ...s, error: errorText(e) }));
      }
    }
    setBusy(false);
  };

  const options = models.map((m) => ({ value: m.name, label: `${shortModel(m.name)} · ${m.parameter_size ?? '?'}` }));
  const runA = runs.find((r) => r.file === ra);
  const runB = runs.find((r) => r.file === rb);
  const runOptions = runs.map((r) => ({ value: r.file ?? r.at, label: runLabel(r) }));
  const categories = [...new Set([...Object.keys(runA?.by_category ?? {}), ...Object.keys(runB?.by_category ?? {})])];
  const better = (x?: number | null, y?: number | null) =>
    x != null && y != null && x > y ? 'teal' : undefined;

  return (
    <Stack>
      <Card withBorder>
        <Title order={6} mb="xs">{t('compare.question')}</Title>
        <Text size="xs" c="dimmed" mb="sm">{t('compare.questionHelp')}</Text>
        <SimpleGrid cols={{ base: 1, sm: 2 }} mb="sm">
          <Select label={t('compare.modelA')} data={options} value={a} onChange={setA} searchable />
          <Select label={t('compare.modelB')} data={options} value={b} onChange={setB} searchable />
        </SimpleGrid>
        <Group align="flex-end" wrap="nowrap">
          <Textarea style={{ flex: 1 }} autosize minRows={1} maxRows={5} placeholder={t('llm.placeholder')}
            value={question} onChange={(e) => setQuestion(e.currentTarget.value)} />
          <Button onClick={ask} loading={busy} disabled={!a || !b || !question.trim()}
            leftSection={<IconArrowsLeftRight size={16} />}>{t('compare.run')}</Button>
        </Group>
        {sides && (
          <SimpleGrid cols={{ base: 1, md: 2 }} mt="md">
            <Answer side={sides[0]} />
            <Answer side={sides[1]} />
          </SimpleGrid>
        )}
      </Card>

      <Card withBorder>
        <Title order={6} mb="xs">{t('compare.bench')}</Title>
        {runs.length < 2 ? (
          <Text size="sm" c="dimmed">{t('compare.benchEmpty')}</Text>
        ) : (
          <>
            <SimpleGrid cols={{ base: 1, sm: 2 }} mb="sm">
              <Select label="A" data={runOptions} value={ra} onChange={setRa} />
              <Select label="B" data={runOptions} value={rb} onChange={setRb} />
            </SimpleGrid>
            {runA && runB && (runA.set ?? 'preguntas') !== (runB.set ?? 'preguntas') && (
              <Text size="sm" c="orange" mb="sm">
                {t('compare.differentSets', { a: runA.set ?? 'preguntas', b: runB.set ?? 'preguntas' })}
              </Text>
            )}
            {runA && runB && (
              <Table>
                <Table.Thead>
                  <Table.Tr>
                    <Table.Th>{t('compare.category')}</Table.Th>
                    <Table.Th>A · {shortModel(runA.config.model)}{runA.config.rag_enabled ? ' + RAG' : ''}</Table.Th>
                    <Table.Th>B · {shortModel(runB.config.model)}{runB.config.rag_enabled ? ' + RAG' : ''}</Table.Th>
                  </Table.Tr>
                </Table.Thead>
                <Table.Tbody>
                  {categories.map((c) => {
                    const x = runA.by_category?.[c]; const y = runB.by_category?.[c];
                    return (
                      <Table.Tr key={c}>
                        <Table.Td>{c}</Table.Td>
                        <Table.Td c={better(x, y)}>{pct(x)}</Table.Td>
                        <Table.Td c={better(y, x)}>{pct(y)}</Table.Td>
                      </Table.Tr>
                    );
                  })}
                  <Table.Tr fw={700}>
                    <Table.Td>{t('compare.total')}</Table.Td>
                    <Table.Td c={better(runA.mean_score, runB.mean_score)}>{pct(runA.mean_score)}</Table.Td>
                    <Table.Td c={better(runB.mean_score, runA.mean_score)}>{pct(runB.mean_score)}</Table.Td>
                  </Table.Tr>
                  <Table.Tr>
                    <Table.Td>{t('llm.m.tps')}</Table.Td>
                    <Table.Td>{runA.mean_tokens_per_second ?? '—'}</Table.Td>
                    <Table.Td>{runB.mean_tokens_per_second ?? '—'}</Table.Td>
                  </Table.Tr>
                </Table.Tbody>
              </Table>
            )}
          </>
        )}
      </Card>
    </Stack>
  );
}
