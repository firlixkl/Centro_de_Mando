// Esqueleto visual: barra superior (idioma y tema), menú lateral y la página activa.
import { useState } from 'react';
import {
  ActionIcon, AppShell, Burger, Group, NavLink, SegmentedControl, Title, Tooltip,
  useComputedColorScheme, useMantineColorScheme,
} from '@mantine/core';
import { useDisclosure } from '@mantine/hooks';
import { IconBrain, IconDatabase, IconFolders, IconMoon, IconScale, IconSun, IconTargetArrow } from '@tabler/icons-react';
import { useI18n, type I18nKey } from './i18n';
import type { Lang } from './api';
import DatasetsPage from './pages/DatasetsPage';
import TrainPage from './pages/TrainPage';
import ModelsPage from './pages/ModelsPage';
import ComparePage from './pages/ComparePage';
import GroupsPage from './pages/GroupsPage';

type Page = 'data' | 'train' | 'models' | 'groups' | 'compare';

const PAGES: { key: Page; label: I18nKey; icon: typeof IconDatabase }[] = [
  { key: 'data', label: 'nav.data', icon: IconDatabase },
  { key: 'train', label: 'nav.train', icon: IconTargetArrow },
  { key: 'models', label: 'nav.models', icon: IconBrain },
  { key: 'groups', label: 'nav.groups', icon: IconFolders },
  { key: 'compare', label: 'nav.compare', icon: IconScale },
];

export default function App() {
  const { t, lang, setLang } = useI18n();
  const [page, setPage] = useState<Page>(() => (localStorage.getItem('page') as Page) || 'data');
  const [opened, { toggle, close }] = useDisclosure();
  const { setColorScheme } = useMantineColorScheme();
  const scheme = useComputedColorScheme('dark');

  const go = (p: Page) => {
    localStorage.setItem('page', p);
    setPage(p);
    close();
  };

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
        {PAGES.map(({ key, label, icon: Icon }) => (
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

      <AppShell.Main>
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
      </AppShell.Main>
    </AppShell>
  );
}
