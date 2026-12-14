// «Ver por dentro»: abrir el modelo de lenguaje y mirar qué pasa en cada capa
// mientras responde. Cada sección lleva una explicación pensada para alguien
// que no sabe nada de redes neuronales.
import { useEffect, useMemo, useState } from 'react';
import {
  Alert, Badge, Button, Card, Code, Group, Loader, NumberInput, Paper, Progress, SegmentedControl, Select,
  SimpleGrid, Slider, Stack, Switch, Table, Text, TextInput, Textarea, Title,
} from '@mantine/core';
import { IconCube, IconEye, IconInfoCircle, IconPlayerPlay, IconPower } from '@tabler/icons-react';
import { projectsApi, shortModel, vizApi, type LlmConfig, type Project, type VizAnalysis, type VizPoint, type VizStatus } from '../api';
import { useI18n } from '../i18n';
import { notifyError } from '../notify';
import Heatmap from '../components/Heatmap';
import Scatter3D from '../components/Scatter3D';
import { Fragments } from '../components/KnowledgeTab';

const show = (s: string) => s.replace(/\n/g, '⏎').replace(/ /g, '·') || '∅';

function Explain({ children }: { children: React.ReactNode }) {
  return (
    <Group gap={6} wrap="nowrap" align="flex-start" mb="sm">
      <IconInfoCircle size={16} style={{ flexShrink: 0, marginTop: 2, opacity: 0.7 }} />
      <Text size="sm" c="dimmed">{children}</Text>
    </Group>
  );
}

export default function InsidePage({ project }: { project: Project }) {
  const { t, errorText } = useI18n();
  const [status, setStatus] = useState<VizStatus | null>(null);
  const [hfModel, setHfModel] = useState('');
  const [prompt, setPrompt] = useState('¿Con qué comando de nmap veo las versiones de los servicios de 10.10.10.5?');
  const [maxTokens, setMaxTokens] = useState(30);
  const [useSystem, setUseSystem] = useState(true);
  const [useRag, setUseRag] = useState(false);
  const [chatCfg, setChatCfg] = useState<LlmConfig | null>(null);
  const [busy, setBusy] = useState(false);
  const [an, setAn] = useState<VizAnalysis | null>(null);
  const [metric, setMetric] = useState<'change' | 'mlp'>('change');
  const [layer, setLayer] = useState(0);
  const [head, setHead] = useState<string>('avg');
  const [att, setAtt] = useState<number[][] | null>(null);
  const [points, setPoints] = useState<VizPoint[] | null>(null);
  const [explained, setExplained] = useState<number[]>([]);
  const [projecting, setProjecting] = useState(false);
  const [asked, setAsked] = useState<string[]>([]);

  const refresh = () => vizApi.status().then((s) => {
    setStatus(s);
    setHfModel((m) => m || s.model || s.default_model);
  }).catch((e) => notifyError(t('common.error'), errorText(e)));
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { refresh(); }, []);
  // El modelo y el RAG que usa el chat de este proyecto, para avisar de las diferencias.
  useEffect(() => {
    projectsApi.config(project.slug).then((c) => { setChatCfg(c); setUseRag(c.rag_enabled); })
      .catch(() => setChatCfg(null));
  }, [project.slug]);
  useEffect(() => {
    if (status?.state !== 'loading') return;
    const id = window.setInterval(refresh, 2000);
    return () => window.clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status?.state]);

  const ready = status?.state === 'ready';
  const run = async () => {
    setBusy(true);
    try {
      const r = await vizApi.analyze(project.slug, prompt, maxTokens, useSystem, useRag);
      setAn(r);
      setLayer(r.attention_layer);
      setHead('avg');
      setAtt(r.attention);
      setAsked((a) => (a.includes(prompt) ? a : [...a, prompt]));
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    if (!an) return;
    vizApi.attention(layer, head === 'avg' ? null : Number(head)).then((r) => setAtt(r.matrix))
      .catch((e) => notifyError(t('common.error'), errorText(e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [layer, head]);

  const project3d = async () => {
    setProjecting(true);
    try {
      const r = await vizApi.projection(project.slug, asked);
      setPoints(r.points);
      setExplained(r.explained);
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    } finally {
      setProjecting(false);
    }
  };

  // Memorizado: si el array cambiara en cada render, el mapa perdería lo marcado.
  const points3d = useMemo(() => (points ?? []).map((p) => ({ ...p, group: p.category })), [points]);
  const mapLabels = useMemo(() => ({
    front: t('inside.map.front'), top: t('inside.map.top'), side: t('inside.map.side'), reset: t('inside.map.reset'),
    help: t('inside.map.nav'), zoomIn: t('inside.map.zoomIn'), zoomOut: t('inside.map.zoomOut'),
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }), [t]);
  const heat = useMemo(() => (an ? (metric === 'change' ? an.layer_change : an.mlp_activity) : []), [an, metric]);
  const tok = (c: number) => (an ? show(an.tokens[c]?.text ?? '') : '');

  return (
    <Stack>
      <div>
        <Title order={3}>{t('nav.inside')}</Title>
        <Text c="dimmed" size="sm">{t('inside.intro')}</Text>
      </div>

      {/* --------------------------------------------------- modelo cargado */}
      <Card withBorder>
        {status && !status.installed ? (
          <Alert color="yellow" title={t('inside.notInstalled')}>
            {t('inside.notInstalledHelp')} <Code>python3 run.py setup-viz</Code>
          </Alert>
        ) : (
          <Stack gap="xs">
            <Explain>{t('inside.whyTorch')}</Explain>
            <Group align="flex-end">
              <TextInput style={{ flex: 1 }} label={t('inside.hfModel')} description={t('inside.hfModelHelp')}
                value={hfModel} onChange={(e) => setHfModel(e.currentTarget.value)} />
              <Button leftSection={<IconPower size={16} />} loading={status?.state === 'loading'}
                onClick={() => vizApi.load(hfModel).then(setStatus).catch((e) => notifyError(t('common.error'), errorText(e)))}>
                {t('inside.load')}
              </Button>
              {ready && <Button variant="default" onClick={() => vizApi.unload().then(setStatus)}>{t('inside.unload')}</Button>}
            </Group>
            {chatCfg && (
              <Text size="xs" c="dimmed">{t('inside.chatModel', { model: shortModel(chatCfg.model) })}</Text>
            )}
            {status?.state === 'loading' && <Text size="sm" c="yellow">{t('inside.loading')}</Text>}
            {status?.state === 'error' && <Text size="sm" c="red">{status.error}</Text>}
            {ready && status && (
              <Group gap="xs">
                <Badge variant="light" color="teal">{status.model}</Badge>
                <Badge variant="light">{t('inside.layers', { n: status.layers ?? 0 })}</Badge>
                <Badge variant="light">{t('inside.heads', { n: status.heads ?? 0 })}</Badge>
                <Badge variant="light">{t('inside.neurons', { n: (status.intermediate ?? 0).toLocaleString() })}</Badge>
                <Badge variant="light">{((status.parameters ?? 0) / 1e9).toFixed(2)} B {t('inside.params')}</Badge>
                <Badge variant="light">{status.device}</Badge>
              </Group>
            )}
          </Stack>
        )}
      </Card>

      {/* --------------------------------------------------------- pregunta */}
      <Card withBorder>
        <Group align="flex-end" wrap="nowrap">
          <Textarea style={{ flex: 1 }} label={t('inside.prompt')} autosize minRows={1} maxRows={4}
            value={prompt} onChange={(e) => setPrompt(e.currentTarget.value)} />
          <NumberInput w={120} label={t('inside.maxTokens')} min={1} max={64} value={maxTokens}
            onChange={(v) => setMaxTokens(Number(v) || 30)} />
          <Button leftSection={<IconEye size={16} />} onClick={run} loading={busy} disabled={!ready || !prompt.trim()}>
            {t('inside.analyze')}
          </Button>
        </Group>
        <Group mt="xs" gap="lg">
          <Switch size="xs" label={t('inside.useSystem')} checked={useSystem}
            onChange={(e) => setUseSystem(e.currentTarget.checked)} />
          <Switch size="xs" label={t('inside.useRag')} checked={useRag} disabled={!chatCfg?.rag_enabled}
            description={chatCfg?.rag_enabled ? undefined : t('inside.useRagOff')}
            onChange={(e) => setUseRag(e.currentTarget.checked)} />
        </Group>
        {an && (
          <Paper withBorder p="sm" mt="sm">
            <Text size="xs" c="dimmed">{t('inside.answer', { ms: Math.round(an.generate_ms), n: an.n_tokens - an.n_prompt })}</Text>
            <Text size="sm" style={{ whiteSpace: 'pre-wrap' }}>{an.answer}</Text>
            {an.rag && an.rag.length > 0 && (
              <>
                <Text size="xs" c="dimmed" mt="sm" mb={4}>{t('inside.ragUsed', { n: an.rag.length })}</Text>
                <Fragments fragments={an.rag} />
              </>
            )}
          </Paper>
        )}
      </Card>

      {an && (
        <>
          {/* -------------------------------------------------- mapa de calor */}
          <Card withBorder>
            <Group justify="space-between" mb="xs">
              <Title order={5}>{t('inside.heat.title')}</Title>
              <SegmentedControl size="xs" value={metric} onChange={(v) => setMetric(v as 'change' | 'mlp')}
                data={[{ value: 'change', label: t('inside.heat.change') }, { value: 'mlp', label: t('inside.heat.mlp') }]} />
            </Group>
            <Explain>{t(metric === 'change' ? 'inside.heat.changeHelp' : 'inside.heat.mlpHelp')}</Explain>
            <Heatmap values={heat} cell={an.tokens.length > 100 ? 6 : 9} logScale={metric === 'mlp'}
              rowLabel={(r) => `L${r + 1}`} colLabel={() => t('inside.heat.hover')}
              highlightCols={(c) => an.tokens[c]?.answer}
              describe={(r, c, v) => t('inside.heat.cell', { layer: r + 1, token: tok(c), value: v.toFixed(3) })} />
            <Text size="xs" c="dimmed">{t('inside.heat.legend')}</Text>
          </Card>

          <SimpleGrid cols={{ base: 1, lg: 2 }}>
            {/* -------------------------------------------------- logit lens */}
            <Card withBorder>
              <Title order={5} mb="xs">{t('inside.lens.title')}</Title>
              <Explain>{t('inside.lens.help')}</Explain>
              <Table striped withRowBorders={false} fz="xs">
                <Table.Tbody>
                  {an.logit_lens.map((l) => (
                    <Table.Tr key={l.layer}>
                      <Table.Td w={46}>{l.layer === 0 ? 'emb' : `L${l.layer}`}</Table.Td>
                      {l.top.map((x, i) => (
                        <Table.Td key={i}>
                          <Group gap={4} wrap="nowrap">
                            <Code>{show(x.text)}</Code>
                            <Progress value={x.p * 100} w={40} size="sm" />
                            <Text size="xs" c="dimmed">{Math.round(x.p * 100)}%</Text>
                          </Group>
                        </Table.Td>
                      ))}
                    </Table.Tr>
                  ))}
                </Table.Tbody>
              </Table>
            </Card>

            {/* ---------------------------------------------------- neuronas */}
            <Card withBorder>
              <Title order={5} mb="xs">{t('inside.neur.title')}</Title>
              <Explain>{t('inside.neur.help')}</Explain>
              <Stack gap={6}>
                {an.top_neurons.slice(0, 14).map((n) => (
                  <Group key={`${n.layer}-${n.neuron}`} gap={6} wrap="nowrap">
                    <Badge variant="light" w={110}>L{n.layer + 1} · #{n.neuron}</Badge>
                    <Text size="xs" w={50}>×{n.relative}</Text>
                    <Group gap={4}>
                      {n.top_tokens.map((x, i) => (
                        <Code key={i} c={x.answer ? 'teal' : undefined}>{show(x.text)}</Code>
                      ))}
                    </Group>
                  </Group>
                ))}
              </Stack>
            </Card>
          </SimpleGrid>

          {/* ------------------------------------------------------- atención */}
          <Card withBorder>
            <Title order={5} mb="xs">{t('inside.att.title')}</Title>
            <Explain>{t('inside.att.help')}</Explain>
            <Group mb="sm" align="flex-end">
              <div style={{ flex: 1 }}>
                <Text size="xs">{t('inside.att.layer', { n: layer + 1, total: an.layers })}</Text>
                <Slider min={0} max={an.layers - 1} value={layer} onChange={setLayer} label={(v) => `L${v + 1}`} />
              </div>
              <Select w={160} size="xs" label={t('inside.att.head')} value={head} onChange={(v) => setHead(v ?? 'avg')}
                data={[{ value: 'avg', label: t('inside.att.avg') },
                  ...Array.from({ length: an.heads }, (_, i) => ({ value: String(i), label: `${t('inside.att.headN')} ${i + 1}` }))]} />
            </Group>
            {att && (
              <Heatmap values={att} cell={an.tokens.length > 100 ? 4 : 6} logScale
                rowLabel={(r) => (r % 10 === 0 ? String(r) : '')} colLabel={() => t('inside.heat.hover')}
                highlightCols={(c) => an.tokens[c]?.answer}
                describe={(r, c, v) => t('inside.att.cell', { from: tok(r), to: tok(c), value: (v * 100).toFixed(1) })} />
            )}
          </Card>
        </>
      )}

      {/* --------------------------------------------------------- mapa 3D */}
      <Card withBorder>
        <Group justify="space-between" mb="xs">
          <Title order={5}>{t('inside.map.title')}</Title>
          <Button size="xs" leftSection={projecting ? <Loader size={12} /> : <IconCube size={14} />}
            onClick={project3d} disabled={!ready || projecting}>{t('inside.map.run')}</Button>
        </Group>
        <Explain>{t('inside.map.help')}</Explain>
        {points && (
          <>
            <Scatter3D points={points3d} explained={explained} labels={mapLabels} />
            <Text size="xs" c="dimmed" mt="xs">
              {t('inside.map.explained', { a: Math.round(explained[0] * 100), b: Math.round(explained[1] * 100), c: Math.round(explained[2] * 100) })}
            </Text>
          </>
        )}
        {!points && <Text size="sm" c="dimmed"><IconPlayerPlay size={12} /> {t('inside.map.empty')}</Text>}
      </Card>
    </Stack>
  );
}
