// Proyectos: cada objetivo (goles, pentesting...) en su propia carpeta, aislado
// del resto. Aquí se ven, se crean y se elige con cuál trabajar.
import { useEffect, useState } from 'react';
import {
  Badge, Button, Card, Code, Group, Modal, SegmentedControl, SimpleGrid, Stack, Text, TextInput,
  Textarea, Title,
} from '@mantine/core';
import { IconCheck, IconMessageChatbot, IconPlus, IconTable } from '@tabler/icons-react';
import { projectsApi, type Project, type ProjectKind } from '../api';
import { useI18n } from '../i18n';
import { notifyError, notifyOk } from '../notify';

interface Props {
  current: string;
  onOpen: (p: Project) => void;
  onChanged: () => void;
}

export default function ProjectsPage({ current, onOpen, onChanged }: Props) {
  const { t, errorText } = useI18n();
  const [projects, setProjects] = useState<Project[]>([]);
  const [draft, setDraft] = useState<{ name: string; goal: string; kind: ProjectKind } | null>(null);
  const [saving, setSaving] = useState(false);

  const load = () => projectsApi.list().then(setProjects)
    .catch((e) => notifyError(t('common.error'), errorText(e)));
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { load(); }, []);

  const create = async () => {
    if (!draft) return;
    setSaving(true);
    try {
      const p = await projectsApi.create(draft.name, draft.goal, draft.kind);
      notifyOk(t('projects.created', { name: p.name }));
      setDraft(null);
      await load();
      onChanged();
      onOpen(p);
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    } finally {
      setSaving(false);
    }
  };

  return (
    <Stack>
      <Group justify="space-between">
        <div>
          <Title order={3}>{t('nav.projects')}</Title>
          <Text c="dimmed" size="sm">{t('projects.intro')}</Text>
        </div>
        <Button leftSection={<IconPlus size={16} />}
          onClick={() => setDraft({ name: '', goal: '', kind: 'classic' })}>
          {t('projects.new')}
        </Button>
      </Group>

      <SimpleGrid cols={{ base: 1, md: 2, lg: 3 }}>
        {projects.map((p) => (
          <Card key={p.slug} withBorder padding="lg"
            style={p.slug === current ? { borderColor: 'var(--mantine-color-teal-6)' } : undefined}>
            <Group justify="space-between" mb="xs" wrap="nowrap">
              <Group gap="xs" wrap="nowrap">
                {p.kind === 'llm' ? <IconMessageChatbot size={20} /> : <IconTable size={20} />}
                <Text fw={600}>{p.name}</Text>
              </Group>
              <Badge variant="light" color={p.kind === 'llm' ? 'grape' : 'blue'}>
                {t(p.kind === 'llm' ? 'projects.kind.llm' : 'projects.kind.classic')}
              </Badge>
            </Group>
            <Text size="sm" c="dimmed" mb="md" lineClamp={3}>{p.goal || t('projects.noGoal')}</Text>
            <Code block mb="md" style={{ fontSize: 11 }}>{p.general ? 'data/' : `proyectos/${p.slug}/`}</Code>
            {p.slug === current ? (
              <Button variant="light" leftSection={<IconCheck size={16} />} disabled>{t('projects.active')}</Button>
            ) : (
              <Button variant="default" onClick={() => onOpen(p)}>{t('projects.open')}</Button>
            )}
          </Card>
        ))}
      </SimpleGrid>

      <Text size="sm" c="dimmed">
        {t('projects.cli')} <Code>python3 run.py nuevo "Goles Real Sociedad" --objetivo "..."</Code>{' '}
        {t('projects.cliLlm')} <Code>--llm</Code>
      </Text>

      <Modal opened={draft !== null} onClose={() => setDraft(null)} title={t('projects.new')}>
        {draft && (
          <Stack>
            <TextInput label={t('projects.name')} placeholder="Goles Real Sociedad" data-autofocus
              value={draft.name} onChange={(e) => setDraft({ ...draft, name: e.currentTarget.value })} />
            <Textarea label={t('projects.goal')} autosize minRows={2}
              value={draft.goal} onChange={(e) => setDraft({ ...draft, goal: e.currentTarget.value })} />
            <div>
              <Text size="sm" fw={500} mb={4}>{t('projects.kind')}</Text>
              <SegmentedControl fullWidth value={draft.kind}
                onChange={(v) => setDraft({ ...draft, kind: v as ProjectKind })}
                data={[
                  { value: 'classic', label: t('projects.kind.classic') },
                  { value: 'llm', label: t('projects.kind.llm') },
                ]} />
              <Text size="xs" c="dimmed" mt={4}>
                {t(draft.kind === 'llm' ? 'projects.kind.llmHelp' : 'projects.kind.classicHelp')}
              </Text>
            </div>
            <Group justify="flex-end">
              <Button variant="default" onClick={() => setDraft(null)}>{t('common.cancel')}</Button>
              <Button onClick={create} loading={saving} disabled={!draft.name.trim()}>{t('projects.create')}</Button>
            </Group>
          </Stack>
        )}
      </Modal>
    </Stack>
  );
}
