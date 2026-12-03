// Campo de formulario generado a partir de la descripción de un parámetro.
// Gracias a esto, un modelo nuevo en el backend aparece aquí sin tocar el frontend.
import { NumberInput, Select, Switch } from '@mantine/core';
import type { Param } from '../api';
import { useI18n } from '../i18n';

interface Props {
  param: Param;
  value: unknown;
  onChange: (v: unknown) => void;
}

export default function ParamField({ param, value, onChange }: Props) {
  const { t, loc } = useI18n();
  const label = loc(param.label);
  const description = loc(param.help) || undefined;

  if (param.type === 'bool') {
    return (
      <Switch label={label} description={description} checked={Boolean(value)}
        onChange={(e) => onChange(e.currentTarget.checked)} mt="xs" />
    );
  }
  if (param.type === 'choice') {
    return (
      <Select label={label} description={description} value={String(value)} allowDeselect={false}
        data={param.choices ?? []} onChange={(v) => onChange(v)} />
    );
  }
  return (
    <NumberInput
      label={label}
      description={description}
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
