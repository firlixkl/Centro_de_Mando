// Modo avanzado: presets + parámetros internos del modelo + opciones generales.
import { useEffect, useState } from 'react';
import { ActionIcon, Button, Divider, Group, Select, SimpleGrid, Stack, Text, TextInput, Tooltip } from '@mantine/core';
import { IconDeviceFloppy, IconTrash } from '@tabler/icons-react';
import { api, type Param, type Preset, type PresetConfig } from '../api';
import { useI18n } from '../i18n';
import { notifyError, notifyOk } from '../notify';
import ParamField from './ParamField';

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

function Fields({ params, values, onChange }: { params: Param[]; values: Values; onChange: (v: Values) => void }) {
  return (
    <SimpleGrid cols={{ base: 1, sm: 2, md: 3 }}>
      {params.map((p) => (
        <ParamField key={p.name} param={p} value={values[p.name]}
          onChange={(v) => onChange({ ...values, [p.name]: v })} />
      ))}
    </SimpleGrid>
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
    <Stack gap="md">
      <Group align="end" wrap="wrap">
        <Select
          label={t('presets.load')}
          placeholder={presets.length ? undefined : t('presets.none')}
          w={240}
          data={presets.map((p) => ({ value: String(p.id), label: p.name }))}
          value={selected}
          onChange={load}
          clearable
        />
        <Tooltip label={t('common.delete')}>
          <ActionIcon variant="subtle" color="red" size="lg" disabled={!selected} onClick={remove} aria-label={t('common.delete')}>
            <IconTrash size={16} />
          </ActionIcon>
        </Tooltip>
        <TextInput label={t('presets.name')} w={220} value={name} onChange={(e) => setName(e.currentTarget.value)} />
        <Button variant="light" leftSection={<IconDeviceFloppy size={16} />} onClick={save} disabled={!name.trim()}>
          {t('presets.save')}
        </Button>
      </Group>

      {props.modelParams.length > 0 && (
        <>
          <Divider label={t('train.advModel')} labelPosition="left" />
          <Fields params={props.modelParams} values={props.modelValues} onChange={props.onModelChange} />
        </>
      )}
      <Divider label={t('train.advGeneral')} labelPosition="left" />
      <Fields params={props.generalParams} values={props.generalValues} onChange={props.onGeneralChange} />
      <Text size="xs" c="dimmed">{t('train.advancedHint')}</Text>
    </Stack>
  );
}
