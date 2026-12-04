// Datos: subir CSV, elegir dataset, ver por páginas y editar filas.
import { useCallback, useEffect, useState } from 'react';
import {
  Badge, Button, Card, FileInput, Group, Pagination, Select, Stack, Table, Text, TextInput, Title,
} from '@mantine/core';
import { IconPlus, IconSparkles, IconTrash, IconUpload } from '@tabler/icons-react';
import { api, type Dataset, type RowsPage } from '../api';
import { useI18n } from '../i18n';
import { notifyError, notifyOk } from '../notify';
import RowEditor from '../components/RowEditor';
import CleanDrawer from '../components/CleanDrawer';

const PAGE_SIZE = 50;

export default function DatasetsPage() {
  const { t, errorText } = useI18n();
  const [list, setList] = useState<Dataset[]>([]);
  const [selected, setSelected] = useState<number | null>(null);
  const [page, setPage] = useState(1);
  const [rows, setRows] = useState<RowsPage | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState('');
  const [uploading, setUploading] = useState(false);
  const [editing, setEditing] = useState<RowsPage['rows'][number] | 'new' | null>(null);
  const [cleaning, setCleaning] = useState(false);

  const fail = useCallback((e: unknown) => {
    notifyError(t('common.error'), errorText(e));
    throw e;
  }, [t, errorText]);

  const loadList = useCallback(async () => {
    const ds = await api.datasets();
    setList(ds);
    setSelected((cur) => (cur && ds.some((d) => d.id === cur) ? cur : ds[0]?.id ?? null));
  }, []);

  const loadRows = useCallback(async () => {
    if (selected == null) return setRows(null);
    setRows(await api.rows(selected, (page - 1) * PAGE_SIZE, PAGE_SIZE));
  }, [selected, page]);

  useEffect(() => { loadList().catch(() => undefined); }, [loadList]);
  useEffect(() => { loadRows().catch(() => undefined); }, [loadRows]);

  const upload = async () => {
    if (!file) return;
    setUploading(true);
    try {
      const ds = await api.uploadDataset(file, name);
      notifyOk(`${t('data.uploaded')}: ${ds.name} (${ds.n_rows} ${t('common.rows')})`);
      setFile(null);
      setName('');
      await loadList();
      setSelected(ds.id);
      setPage(1);
    } catch (e) {
      notifyError(t('common.error'), errorText(e));
    } finally {
      setUploading(false);
    }
  };

  const removeDataset = async () => {
    if (selected == null || !window.confirm(t('common.confirmDelete'))) return;
    await api.deleteDataset(selected).catch(fail);
    setSelected(null);
    await loadList();
  };

  const current = list.find((d) => d.id === selected);
  const total = rows?.total ?? 0;
  const from = total ? (page - 1) * PAGE_SIZE + 1 : 0;
  const to = Math.min(page * PAGE_SIZE, total);

  return (
    <Stack>
      <Card withBorder>
        <Stack gap="xs">
          <Title order={5}>{t('data.upload')}</Title>
          <Text size="sm" c="dimmed">{t('data.uploadHint')}</Text>
          <Group align="end">
            <FileInput
              label={t('data.file')}
              placeholder="datos.csv"
              accept=".csv,.tsv,.txt,text/csv"
              value={file}
              onChange={setFile}
              clearable
              w={280}
            />
            <TextInput label={t('data.name')} value={name} onChange={(e) => setName(e.currentTarget.value)} w={220} />
            <Button leftSection={<IconUpload size={16} />} onClick={upload} loading={uploading} disabled={!file}>
              {t('data.upload')}
            </Button>
          </Group>
        </Stack>
      </Card>

      {list.length === 0 ? (
        <Text c="dimmed">{t('data.none')}</Text>
      ) : (
        <Card withBorder>
          <Stack>
            <Group justify="space-between" align="end">
              <Group align="end">
                <Select
                  label={t('data.select')}
                  value={selected?.toString() ?? null}
                  onChange={(v) => { setSelected(v ? Number(v) : null); setPage(1); }}
                  data={list.map((d) => ({ value: String(d.id), label: d.name }))}
                  allowDeselect={false}
                  w={260}
                />
                {current && (
                  <Group gap={6} pb={6}>
                    <Badge variant="light">{current.n_rows.toLocaleString()} {t('common.rows')}</Badge>
                    <Badge variant="light" color="gray">{current.columns.length} {t('common.columns')}</Badge>
                  </Group>
                )}
              </Group>
              <Group>
                <Button leftSection={<IconSparkles size={16} />} onClick={() => setCleaning(true)}>
                  {t('clean.button')}
                </Button>
                <Button variant="light" leftSection={<IconPlus size={16} />} onClick={() => setEditing('new')}>
                  {t('data.addRow')}
                </Button>
                <Button variant="subtle" color="red" leftSection={<IconTrash size={16} />} onClick={removeDataset}>
                  {t('data.deleteDataset')}
                </Button>
              </Group>
            </Group>

            {rows && (
              <>
                <Table.ScrollContainer minWidth={500} maxHeight={560}>
                  <Table striped highlightOnHover stickyHeader withTableBorder fz="sm">
                    <Table.Thead>
                      <Table.Tr>
                        <Table.Th c="dimmed">#</Table.Th>
                        {rows.columns.map((c) => <Table.Th key={c}>{c}</Table.Th>)}
                      </Table.Tr>
                    </Table.Thead>
                    <Table.Tbody>
                      {rows.rows.map((r) => (
                        <Table.Tr key={r._rowid} onClick={() => setEditing(r)} style={{ cursor: 'pointer' }}>
                          <Table.Td c="dimmed">{r._rowid}</Table.Td>
                          {rows.columns.map((c) => (
                            <Table.Td key={c} maw={320} style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                              {r[c] === null ? <Text span c="dimmed" size="xs">{t('common.empty')}</Text> : String(r[c])}
                            </Table.Td>
                          ))}
                        </Table.Tr>
                      ))}
                    </Table.Tbody>
                  </Table>
                </Table.ScrollContainer>
                <Group justify="space-between">
                  <Text size="sm" c="dimmed">{t('data.page', { from, to, total })}</Text>
                  <Pagination total={Math.max(1, Math.ceil(total / PAGE_SIZE))} value={page} onChange={setPage} size="sm" />
                </Group>
              </>
            )}
          </Stack>
        </Card>
      )}

      <CleanDrawer
        dataset={current ?? null}
        opened={cleaning}
        onClose={() => setCleaning(false)}
        onDone={async (ds) => {
          await loadList();
          setSelected(ds.id);
          setPage(1);
          await loadRows();
        }}
      />

      {current && (
        <RowEditor
          opened={editing !== null}
          title={editing === 'new' ? t('data.addRow') : t('data.editRow')}
          columns={current.columns}
          initial={editing === 'new' ? null : editing}
          onClose={() => setEditing(null)}
          onSave={async (values) => {
            if (editing === 'new') await api.addRow(current.id, values).catch(fail);
            else if (editing) await api.updateRow(current.id, editing._rowid, values).catch(fail);
            notifyOk(t('data.saved'));
            await Promise.all([loadRows(), loadList()]);
          }}
          onDelete={editing && editing !== 'new' ? async () => {
            await api.deleteRow(current.id, editing._rowid).catch(fail);
            await Promise.all([loadRows(), loadList()]);
          } : undefined}
        />
      )}
    </Stack>
  );
}
