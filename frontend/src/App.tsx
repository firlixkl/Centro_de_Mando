// Esqueleto visual: barra superior (proyecto, idioma y tema), menú lateral y la página activa.
import { useEffect, useState } from 'react';
import {
  ActionIcon, Alert, AppShell, Burger, Button, Divider, Group, NavLink, SegmentedControl, Select, Title, Tooltip,
  useComputedColorScheme, useMantineColorScheme,
} from '@mantine/core';
import { useDisclosure } from '@mantine/hooks';
import {
  IconAlertTriangle, IconBrain, IconDatabase, IconEye, IconFolders, IconLayoutGrid, IconMessageChatbot, IconMoon, IconScale, IconSun,
  IconTargetArrow,
} from '@tabler/icons-react';
import { useI18n, type I18nKey } from './i18n';
import { ApiError, currentProject, projectsApi, type Lang, type Project } from './api';
import DatasetsPage from './pages/DatasetsPage';
import TrainPage from './pages/TrainPage';
import ModelsPage from './pages/ModelsPage';
import ComparePage from './pages/ComparePage';
import GroupsPage from './pages/GroupsPage';
import ProjectsPage from './pages/ProjectsPage';
import InferencePage from './pages/InferencePage';
import InsidePage from './pages/InsidePage';

type Page = 'projects' | 'inference' | 'inside' | 'data' | 'train' | 'models' | 'groups' | 'compare';

// Páginas según el tipo de proyecto: ML clásico (tablas) o modelo de lenguaje.
const LLM_PAGES: { key: Page; label: I18nKey; icon: typeof IconDatabase }[] = [
  { key: 'inference', label: 'nav.inference', icon: IconMessageChatbot },
  { key: 'inside', label: 'nav.inside', icon: IconEye },
];
const CLASSIC_PAGES: { key: Page; label: I18nKey; icon: typeof IconDatabase }[] = [
  { key: 'data', label: 'nav.data', icon: IconDatabase },
  { key: 'train', label: 'nav.train', icon: IconTargetArrow },
  { key: 'models', label: 'nav.models', icon: IconBrain },
  { key: 'groups', label: 'nav.groups', icon: IconFolders },
  { key: 'compare', label: 'nav.compare', icon: IconScale },
];

export default function App() {
  const { t, lang, setLang } = useI18n();
  const [page, setPage] = useState<Page>(() => (localStorage.getItem('page') as Page) || 'projects');
  const [projects, setProjects] = useState<Project[]>([]);
  const [slug, setSlug] = useState(currentProject);
  const project = projects.find((p) => p.slug === slug) ?? null;
  const pages = project?.kind === 'llm' ? LLM_PAGES : CLASSIC_PAGES;

  // Comprobación de arranque: ¿la API que contesta es Centro de mando?
  const [health, setHealth] = useState<'ok' | 'wrongApp' | 'down' | null>(null);
  const checkHealth = () => projectsApi.health()
    .then((h) => { setHealth(h.app === 'centro-de-mando' ? 'ok' : 'wrongApp'); if (h.app === 'centro-de-mando') loadProjects(); })
    .catch((e) => setHealth(e instanceof ApiError && e.code === 'route_not_found' ? 'wrongApp' : 'down'));

  const loadProjects = () => projectsApi.list().then((list) => {
    setProjects(list);
    if (!list.some((p) => p.slug === currentProject())) openProject('general');
  }).catch(() => undefined);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { checkHealth(); }, []);

  // Si la página guardada no existe en este tipo de proyecto, vuelve a Proyectos.
  useEffect(() => {
    if (project && page !== 'projects' && !pages.some((p) => p.key === page)) go('projects');
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [project, page]);

  function openProject(s: string) {
    localStorage.setItem('project', s);
    setSlug(s);
  }
  const [opened, { toggle, close }] = useDisclosure();
  const { setColorScheme } = useMantineColorScheme();
  const scheme = useComputedColorScheme('dark');

  function go(p: Page) {
    localStorage.setItem('page', p);
    setPage(p);
    close();
  }

  return (
    <AppShell
      header={{ height: 56 }}
      navbar={{ width: 210, breakpoint: 'sm', collapsed: { mobile: !opened } }}
      padding="lg"
    >
      <AppShell.Header>
        <Group h="100%" px="md" justify="space-between">
          <Group gap="xs">
            <Burger opened={opened} onClick={toggle} hiddenFrom="sm" size="sm" />
            <IconBrain size={22} />
            <Title order={4}>{t('app.title')}</Title>
          </Group>
          <Group gap="xs">
            <Select size="xs" w={220} aria-label={t('nav.projects')} allowDeselect={false}
              value={slug} data={projects.map((p) => ({ value: p.slug, label: p.name }))}
              onChange={(v) => v && openProject(v)} />
            <SegmentedControl
              size="xs"
              value={lang}
              onChange={(v) => setLang(v as Lang)}
              data={[{ label: 'ES', value: 'es' }, { label: 'EN', value: 'en' }]}
            />
            <Tooltip label={t('theme.toggle')}>
              <ActionIcon
                variant="default"
                size="lg"
                aria-label={t('theme.toggle')}
                onClick={() => setColorScheme(scheme === 'dark' ? 'light' : 'dark')}
              >
                {scheme === 'dark' ? <IconSun size={18} /> : <IconMoon size={18} />}
              </ActionIcon>
            </Tooltip>
          </Group>
        </Group>
      </AppShell.Header>

      <AppShell.Navbar p="sm">
        <NavLink label={t('nav.projects')} leftSection={<IconLayoutGrid size={18} />}
          active={page === 'projects'} onClick={() => go('projects')} style={{ borderRadius: 8 }} />
        <Divider my="xs" label={project?.name} labelPosition="left" />
        {pages.map(({ key, label, icon: Icon }) => (
          <NavLink
            key={key}
            label={t(label)}
            leftSection={<Icon size={18} />}
            active={page === key}
            onClick={() => go(key)}
            style={{ borderRadius: 8 }}
          />
        ))}
      </AppShell.Navbar>

      {/* key={slug}: al cambiar de proyecto las páginas se recargan con sus datos. */}
      <AppShell.Main key={slug}>
        {health && health !== 'ok' && (
          <Alert color="red" mb="lg" icon={<IconAlertTriangle size={20} />} title={t('health.title')}>
            {t(health === 'wrongApp' ? 'health.wrongApp' : 'health.down')}
            <Button size="xs" variant="white" color="red" ml="md" onClick={checkHealth}>{t('health.retry')}</Button>
          </Alert>
        )}
        {health === 'ok' && (<>
        {page === 'projects' && (
          <ProjectsPage current={slug} onChanged={loadProjects}
            onOpen={(p) => { openProject(p.slug); go(p.kind === 'llm' ? 'inference' : 'data'); }} />
        )}
        {page === 'inference' && project?.kind === 'llm' && <InferencePage project={project} />}
        {page === 'inside' && project?.kind === 'llm' && <InsidePage project={project} />}
        {page === 'data' && <DatasetsPage />}
        {page === 'train' && <TrainPage />}
        {page === 'models' && <ModelsPage />}
        {page === 'groups' && (
          <GroupsPage onCompare={(ids) => {
            localStorage.setItem('compare', JSON.stringify(ids.map(String)));
            go('compare');
          }} />
        )}
        {page === 'compare' && <ComparePage />}
        </>)}
      </AppShell.Main>
    </AppShell>
  );
}
