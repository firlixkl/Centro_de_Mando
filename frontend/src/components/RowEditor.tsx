// Modal para editar, añadir o borrar una fila de un dataset.
import { useEffect, useState } from 'react';
import { Button, Group, Modal, ScrollArea, Stack, Text, TextInput } from '@mantine/core';
import { useI18n } from '../i18n';

interface Props {
  opened: boolean;
  title: string;
  columns: string[];
  initial: Record<string, unknown> | null; // null = fila nueva
  onClose: () => void;
  onSave: (values: Record<string, string>) => Promise<void>;
  onDelete?: () => Promise<void>;
}

const toText = (v: unknown) => (v === null || v === undefined ? '' : String(v));

export default function RowEditor({ opened, title, columns, initial, onClose, onSave, onDelete }: Props) {
  const { t } = useI18n();
  const [values, setValues] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (opened) setValues(Object.fromEntries(columns.map((c) => [c, toText(initial?.[c])])));
  }, [opened, columns, initial]);

  const run = async (fn: () => Promise<void>) => {
    setBusy(true);
    try {
      await fn();
      onClose();
    } catch {
      /* el error ya se notificó */
    } finally {
      setBusy(false);
    }
  };

  // Solo se envían los campos cambiados (en filas nuevas, los no vacíos).
  const changed = () =>
    Object.fromEntries(
      Object.entries(values).filter(([c, v]) => (initial ? v !== toText(initial[c]) : v !== '')),
    );

  return (
    <Modal opened={opened} onClose={onClose} title={title} size="lg">
      <Stack>
        <Text size="sm" c="dimmed">{t('data.emptyHint')}</Text>
        <ScrollArea.Autosize mah="60vh">
          <Stack gap="xs">
            {columns.map((c) => (
              <TextInput
                key={c}
                label={c}
                value={values[c] ?? ''}
                onChange={(e) => {
                  const v = e.currentTarget.value;
                  setValues((s) => ({ ...s, [c]: v }));
                }}
              />
            ))}
          </Stack>
        </ScrollArea.Autosize>
        <Group justify="space-between">
          {onDelete ? (
            <Button color="red" variant="subtle" loading={busy} onClick={() => run(onDelete)}>
              {t('common.delete')}
            </Button>
          ) : <span />}
          <Group>
            <Button variant="default" onClick={onClose}>{t('common.cancel')}</Button>
            <Button loading={busy} onClick={() => run(() => onSave(changed()))}>
              {t('common.save')}
            </Button>
          </Group>
        </Group>
      </Stack>
    </Modal>
  );
}
