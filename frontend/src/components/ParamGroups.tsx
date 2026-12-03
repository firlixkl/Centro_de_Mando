// Agrupa parámetros por su `group` en bloques con título y borde, con los
// campos alineados en rejilla. Oculta los que no aplican (show_if).
import { SimpleGrid, Stack, Paper, Text } from '@mantine/core';
import type { Param } from '../api';
import { useI18n, type I18nKey } from '../i18n';
import ParamField, { isVisible } from './ParamField';

type Values = Record<string, unknown>;

interface Props {
  params: Param[];
  values: Values;
  onChange: (v: Values) => void;
  /** Sin título de grupo ni marco (para los parámetros básicos). */
  plain?: boolean;
}

export default function ParamGroups({ params, values, onChange, plain }: Props) {
  const { t } = useI18n();
  const visible = params.filter((p) => isVisible(p, values));
  const groups = [...new Set(visible.map((p) => p.group))];

  const grid = (ps: Param[]) => (
    <SimpleGrid cols={{ base: 1, sm: 2, lg: 3 }} spacing="md" verticalSpacing="sm">
      {ps.map((p) => (
        <ParamField key={p.name} param={p} value={values[p.name]}
          onChange={(v) => onChange({ ...values, [p.name]: v })} />
      ))}
    </SimpleGrid>
  );

  if (plain) return grid(visible);

  return (
    <Stack gap="sm">
      {groups.map((g) => (
        <Paper key={g} withBorder p="sm" radius="md" bg="var(--mantine-color-body)">
          <Text size="xs" fw={700} tt="uppercase" c="dimmed" mb="xs" style={{ letterSpacing: 0.5 }}>
            {t(`group.${g}` as I18nKey)}
          </Text>
          {grid(visible.filter((p) => p.group === g))}
        </Paper>
      ))}
    </Stack>
  );
}
