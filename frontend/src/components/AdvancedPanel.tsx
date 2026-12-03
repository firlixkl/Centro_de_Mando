// Modo avanzado: presets + parámetros internos del modelo + opciones generales.
import { useEffect, useState } from 'react';
import { ActionIcon, Button, Group, Paper, Select, Stack, Text, TextInput, Title, Tooltip } from '@mantine/core';
import { IconAdjustments, IconBookmark, IconDatabase, IconDeviceFloppy, IconTrash } from '@tabler/icons-react';
import { api, type Param, type Preset, type PresetConfig } from '../api';
import { useI18n } from '../i18n';
import { notifyError, notifyOk } from '../notify';
import ParamGroups from './ParamGroups';

type Values = Record<string, unknown>;

interface Props {
  modelParams: Param[];
  modelValues: Values;
  onModelChange: (v: Values) => void;
  generalParams: Param[];
  generalValues: Values;
  onGeneralChange: (v: Values) => void;
  currentConfig: () => PresetConfig | null;
  onLoadPreset: (c: PresetConfig) => void;
}

function Section({ icon, title, hint, children }: { icon: React.ReactNode; title: string; hint?: string; children: React.ReactNode }) {
  return (
    <Stack gap="xs">
      <Group gap={8}>
        {icon}
        <Title order={6}>{title}</Title>
      </Group>
      {hint && <Text size="xs" c="dimmed" mt={-4}>{hint}</Text>}
      {children}
    </Stack>
  );
}

export default function AdvancedPanel(props: Props) {
  const { t, errorText } = useI18n();
  const [presets, setPresets] = useState<Preset[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [name, setName] = useState('');

  const reload = () => api.presets().then(setPresets).catch(() => undefined);
  useEffect(() => { reload(); }, []);

  const save = async () => {
    const config = props.currentConfig();
    if (!config || !name.trim()) return;
    try {
      const p = await api.savePreset(name.trim(), config);
      notifyOk(t('presets.saved'));
      await reload();
      setSelected(String(p.id));
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    }
  };

  const load = (id: string | null) => {
    setSelected(id);
    const p = presets.find((x) => String(x.id) === id);
    if (p) {
      props.onLoadPreset(p.config);
      setName(p.name);
      notifyOk(`${t('presets.loaded')}: ${p.name}`);
    }
  };

  const remove = async () => {
    if (!selected || !window.confirm(t('common.confirmDelete'))) return;
    await api.deletePreset(Number(selected)).catch((e) => notifyError(t('common.error'), errorText(e)));
    setSelected(null);
    reload();
  };

  return (
    <Stack gap="lg">
      <Section icon={<IconBookmark size={18} />} title={t('presets.title')} hint={t('presets.hint')}>
        <Paper withBorder p="sm" radius="md" bg="var(--mantine-color-body)">
          <Group align="end" justify="space-between" wrap="wrap" gap="md">
            <Group align="end" gap="xs">
              <Select
                label={t('presets.load')}
                placeholder={presets.length ? t('presets.pick') : t('presets.none')}
                w={260}
                data={presets.map((p) => ({ value: String(p.id), label: p.name }))}
                value={selected}
                onChange={load}
                clearable
              />
              <Tooltip label={t('common.delete')}>
                <ActionIcon variant="subtle" color="red" size={36} disabled={!selected} onClick={remove} aria-label={t('common.delete')}>
                  <IconTrash size={16} />
                </ActionIcon>
              </Tooltip>
            </Group>
            <Group align="end" gap="xs">
              <TextInput label={t('presets.name')} w={220} value={name} onChange={(e) => setName(e.currentTarget.value)} />
              <Button variant="light" leftSection={<IconDeviceFloppy size={16} />} onClick={save} disabled={!name.trim()}>
                {t('presets.save')}
              </Button>
            </Group>
          </Group>
        </Paper>
      </Section>

      {props.modelParams.length > 0 && (
        <Section icon={<IconAdjustments size={18} />} title={t('train.advModel')} hint={t('train.advModelHint')}>
          <ParamGroups params={props.modelParams} values={props.modelValues} onChange={props.onModelChange} />
        </Section>
      )}

      <Section icon={<IconDatabase size={18} />} title={t('train.advGeneral')} hint={t('train.advGeneralHint')}>
        <ParamGroups params={props.generalParams} values={props.generalValues} onChange={props.onGeneralChange} />
      </Section>
    </Stack>
  );
}
