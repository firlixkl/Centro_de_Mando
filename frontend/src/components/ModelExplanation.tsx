// Parámetros de un modelo: a la izquierda el JSON tal cual, a la derecha
// el mismo contenido explicado en lenguaje natural.
import { Badge, Code, Group, List, Paper, ScrollArea, SimpleGrid, Stack, Text, Title } from '@mantine/core';
import type { Algorithm, Model, Param } from '../api';
import { useI18n } from '../i18n';
import { isVisible } from './ParamField';

interface Props {
  model: Model;
  algorithm: Algorithm | undefined;
  generalParams: Param[];
}

export default function ModelExplanation({ model, algorithm, generalParams }: Props) {
  const { t, loc } = useI18n();

  const fmt = (p: Param, v: unknown): string => {
    if (v === null || v === undefined) return p.nullable ? t('explain.unlimited') : '—';
    if (p.type === 'bool') return v ? t('explain.yes') : t('explain.no');
    if (p.type === 'choice') return loc(p.choice_labels?.[String(v)]) || String(v);
    return typeof v === 'number' ? v.toLocaleString() : String(v);
  };

  const Items = ({ params, values }: { params: Param[]; values: Record<string, unknown> }) => (
    <List size="sm" spacing={6}>
      {params.filter((p) => p.name in values && isVisible(p, values)).map((p) => {
        const changed = JSON.stringify(values[p.name]) !== JSON.stringify(p.default);
        return (
          <List.Item key={p.name}>
            <Group gap={6} wrap="wrap">
              <Text size="sm"><b>{loc(p.label)}</b>: {fmt(p, values[p.name])}</Text>
              {changed && <Badge size="xs" variant="light" color="yellow">{t('explain.changed')}</Badge>}
            </Group>
            {loc(p.help) && <Text size="xs" c="dimmed">{loc(p.help)}</Text>}
          </List.Item>
        );
      })}
    </List>
  );

  const cols = Object.entries(model.features)
    .map(([c, k]) => `${c} (${t(`train.kind.${k}`).toLowerCase()})`).join(', ');
  const adv = model.advanced ?? {};
  const hasAdvanced = Boolean(adv.general || adv.model);
  const json = JSON.stringify({ params: model.params, advanced: adv, features: model.features }, null, 2);

  return (
    <SimpleGrid cols={{ base: 1, md: 2 }} spacing="md">
      <Stack gap={6}>
        <Text size="xs" fw={700} tt="uppercase" c="dimmed">{t('explain.code')}</Text>
        <ScrollArea.Autosize mah={520}>
          <Code block>{json}</Code>
        </ScrollArea.Autosize>
      </Stack>
      <Stack gap={6}>
        <Text size="xs" fw={700} tt="uppercase" c="dimmed">{t('explain.plain')}</Text>
        <Paper withBorder p="md" radius="md">
          <ScrollArea.Autosize mah={490}>
            <Stack gap="md">
              <Text size="sm">
                {t('explain.summary', {
                  algo: loc(algorithm?.label) || model.algorithm,
                  task: t(model.task === 'classification' ? 'explain.task.classification' : 'explain.task.regression'),
                  target: model.target,
                  n: Object.keys(model.features).length,
                  cols,
                })}
              </Text>
              {algorithm && algorithm.params.length > 0 && (
                <Stack gap={6}>
                  <Title order={6}>{t('train.basicParams')}</Title>
                  <Items params={algorithm.params} values={model.params} />
                </Stack>
              )}
              {hasAdvanced ? (
                <>
                  {algorithm && algorithm.advanced_params.length > 0 && adv.model && (
                    <Stack gap={6}>
                      <Title order={6}>{t('train.advModel')}</Title>
                      <Items params={algorithm.advanced_params} values={adv.model} />
                    </Stack>
                  )}
                  {adv.general && (
                    <Stack gap={6}>
                      <Title order={6}>{t('train.advGeneral')}</Title>
                      <Items params={generalParams} values={adv.general} />
                    </Stack>
                  )}
                </>
              ) : (
                <Text size="xs" c="dimmed">{t('explain.oldModel')}</Text>
              )}
            </Stack>
          </ScrollArea.Autosize>
        </Paper>
      </Stack>
    </SimpleGrid>
  );
}
