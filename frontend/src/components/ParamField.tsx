// Campo de formulario generado a partir de la descripción de un parámetro.
// Gracias a esto, un modelo nuevo en el backend aparece aquí sin tocar el frontend.
// La ayuda va en un icono (i) junto a la etiqueta: así todos los campos quedan
// a la misma altura, tengan o no explicación.
import { Group, Input, NumberInput, Select, Switch, Text, Tooltip } from '@mantine/core';
import { IconInfoCircle } from '@tabler/icons-react';
import type { Param } from '../api';
import { useI18n } from '../i18n';

interface Props {
  param: Param;
  value: unknown;
  onChange: (v: unknown) => void;
}

export function ParamLabel({ param }: { param: Param }) {
  const { loc } = useI18n();
  const help = loc(param.help);
  return (
    <Group gap={4} wrap="nowrap" component="span">
      <Text span size="sm" fw={500}>{loc(param.label)}</Text>
      {help && (
        <Tooltip label={help} multiline w={280} withArrow>
          <IconInfoCircle size={15} style={{ opacity: 0.6, cursor: 'help', flexShrink: 0 }} />
        </Tooltip>
      )}
    </Group>
  );
}

export default function ParamField({ param, value, onChange }: Props) {
  const { t, loc } = useI18n();
  const label = <ParamLabel param={param} />;

  if (param.type === 'bool') {
    // Mismo alto que un input: etiqueta arriba e interruptor centrado en una caja de 36 px.
    return (
      <Input.Wrapper label={label}>
        <Group h={36} align="center">
          <Switch checked={Boolean(value)} onChange={(e) => onChange(e.currentTarget.checked)}
            aria-label={loc(param.label)} />
        </Group>
      </Input.Wrapper>
    );
  }
  if (param.type === 'choice') {
    return (
      <Select label={label} value={String(value)} allowDeselect={false} aria-label={loc(param.label)}
        data={(param.choices ?? []).map((c) => ({ value: c, label: loc(param.choice_labels?.[c]) || c }))}
        onChange={(v) => onChange(v)} />
    );
  }
  return (
    <NumberInput
      label={label}
      aria-label={loc(param.label)}
      placeholder={param.nullable ? t('train.unlimited') : undefined}
      value={value === null || value === undefined ? '' : (value as number)}
      onChange={(v) => onChange(v === '' ? null : v)}
      min={param.min ?? undefined}
      max={param.max ?? undefined}
      allowDecimal={param.type === 'float'}
      decimalScale={param.type === 'float' ? 6 : 0}
    />
  );
}

/** ¿Debe verse este parámetro con los valores actuales? (p. ej. solo en modo sgd) */
export const isVisible = (p: Param, values: Record<string, unknown>) =>
  !p.show_if || Object.entries(p.show_if).every(([k, v]) => values[k] === v);
