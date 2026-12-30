import { describe, expect, it } from 'vitest';
import { runTool } from '../../src/agent/tools';
import { NetGate } from '../../src/gate/netgate';
import {
  SOFTN_FULLSTACK_SQLITE,
  buildSoftn,
  checkProject,
  findApps,
  importSoftn,
  isSoftnApp,
  isWebApp,
} from '../../src/softn/softn';
import { exampleCatalogue } from '../../src/softn/knowledge';
import INDEX_PHP from '../../starters/react-php/backend/index.php?raw';
import SCHEMA_SQL from '../../starters/react-php/db/schema.sql?raw';
import APP_TSX from '../../starters/react-php/src/App.tsx?raw';
import AGENTS_CLIENT from '../../../platform/protocol/clients/javascript/oaiy-agents.js?raw';
import { validateAppDatabases } from '../../src/softn/sqlite';
import { Vfs } from '../../src/vfs/vfs';

const makeCtx = () => ({
  vfs: new Vfs(),
  gate: new NetGate(),
  reads: new Map<string, number>(),
  shell: { cwd: '/', env: {} },
});

const callTool = (ctx: ReturnType<typeof makeCtx>, name: string, input: Record<string, unknown> = {}) =>
  runTool({ id: `t-${name}`, name, input }, ctx);

describe('SoftN Container v2 full-stack & XDB SQLite harness', () => {
  it('leaves an app that opens after sqlite_execute, whose seeds the saved file holds, and shows and checks its migrations', async () => {
    const ctx = makeCtx();
    await callTool(ctx, 'softn_examples', { name: 'react-php', install_to: 'apps' });
    const [app] = findApps(ctx.vfs);
    const manifest = () => JSON.parse(ctx.vfs.readText(`${app}/manifest.json`)) as { databases: Array<Record<string, unknown>> };
    const query = async (sql: string) => (JSON.parse((await callTool(ctx, 'sqlite_query', { app, sql })).content) as { rows: unknown[] }).rows;

    // A migration is in what the tools show, and its mistakes in the check.
    const declare = (extra: Record<string, unknown>) => ctx.vfs.writeFile(`/${app}/manifest.json`, JSON.stringify({ ...manifest(), databases: [{ ...manifest().databases[0], ...extra }] }));
    declare({ schemaVersion: 1, migrations: [{ version: 1, file: 'db/001-note.sql' }] });
    ctx.vfs.writeFile(`/${app}/db/001-note.sql`, "ALTER TABLE jbos ADD COLUMN note TEXT NOT NULL DEFAULT '-';");
    expect(await validateAppDatabases(ctx.vfs, app)).toEqual([expect.objectContaining({ level: 'error', file: 'db/001-note.sql', message: expect.stringContaining('no such table: jbos') })]);
    ctx.vfs.writeFile(`/${app}/db/001-note.sql`, "ALTER TABLE jobs ADD COLUMN note TEXT NOT NULL DEFAULT '-';");
    expect(await validateAppDatabases(ctx.vfs, app)).toEqual([]);
    expect(await query('SELECT id, note FROM jobs')).toEqual([{ id: 1, note: '-' }, { id: 2, note: '-' }]);

    const run = await callTool(ctx, 'sqlite_execute', { app, sql: "UPDATE jobs SET note = 'ring first' WHERE id = 1" });
    expect(run.isError, run.content).toBe(false);
    expect(JSON.parse(run.content).note).toContain('manifest.json no longer runs db/schema.sql');
    expect(manifest().databases[0]).not.toHaveProperty('seedSql');
    expect(await validateAppDatabases(ctx.vfs, app)).toEqual([]);
    expect(await query('SELECT id, note FROM jobs')).toEqual([{ id: 1, note: 'ring first' }, { id: 2, note: '-' }]);
    // (in the runtime's own ledger, so that it does not run the migration again)
    expect(await query('SELECT version, length(checksum) AS n, file FROM _softn_migrations')).toEqual([{ version: 1, n: 64, file: 'db/001-note.sql' }]);

    // One changed after the file had it, or with a transaction of its own, keeps the app from opening.
    const first = ctx.vfs.readText(`${app}/db/001-note.sql`);
    ctx.vfs.writeFile(`/${app}/db/001-note.sql`, `${first}\nALTER TABLE jobs ADD COLUMN colour TEXT;`);
    expect(await validateAppDatabases(ctx.vfs, app)).toEqual([expect.objectContaining({ level: 'error', file: 'db/001-note.sql', message: expect.stringContaining('migration 1 was changed after') })]);
    ctx.vfs.writeFile(`/${app}/db/001-note.sql`, first);
    const both = (sql: string) => declare({ schemaVersion: 2, migrations: [{ version: 1, file: 'db/001-note.sql' }, { version: 2, sql }] });
    both('BEGIN; ALTER TABLE jobs ADD COLUMN colour TEXT; COMMIT;');
    expect(await validateAppDatabases(ctx.vfs, app)).toEqual([expect.objectContaining({ level: 'error', message: expect.stringContaining('transaction') })]);
    both('ALTER TABLE jobs ADD COLUMN colour TEXT;');
    expect(await validateAppDatabases(ctx.vfs, app)).toEqual([]);

    // Seeds put back beside the file are run on it: an error, or rows twice.
    declare({ seedSql: 'db/schema.sql' });
    expect(await validateAppDatabases(ctx.vfs, app)).toEqual([expect.objectContaining({ level: 'error', file: 'db/schema.sql', message: expect.stringMatching(/begins with desk\.db and runs this on it as well: .*already exists.*Keep one of them/) })]);
    declare({ seedSql: "INSERT INTO customers (name) VALUES ('New ' || (SELECT count(*) FROM customers));" });
    expect((await validateAppDatabases(ctx.vfs, app)).map((f) => f.level)).toEqual(['warning']);
    declare({ seedSql: "CREATE TABLE IF NOT EXISTS tags (t TEXT); INSERT INTO tags VALUES ('a');" });
    expect(await validateAppDatabases(ctx.vfs, app)).toEqual([expect.objectContaining({ level: 'warning', message: expect.stringContaining('adds 1 more row.') })]);
  });

  it("installs the React + PHP starter as it is on disk, with nothing for the check to say, and lists it among the starters", async () => {
    const ctx = makeCtx();
    const installed = await callTool(ctx, 'softn_examples', { name: 'react-php', install_to: 'apps' });
    expect(installed.isError).toBe(false);
    const [root] = findApps(ctx.vfs);
    expect(root).toBe('apps/Repair-Desk');
    expect(checkProject(ctx.vfs, root)).toEqual([]);
    expect(await validateAppDatabases(ctx.vfs, root)).toEqual([]);
    const onDisk: Record<string, string> = { 'src/App.tsx': APP_TSX, 'backend/index.php': INDEX_PHP, 'db/schema.sql': SCHEMA_SQL };
    for (const [path, text] of Object.entries(onDisk)) expect(ctx.vfs.readText(`${root}/${path}`).replaceAll('\r\n', '\n')).toBe(text.replaceAll('\r\n', '\n'));
    const listed = (await exampleCatalogue()).find((e) => e.slug === 'react-php');
    expect(listed).toMatchObject({ name: 'Repair Desk', tags: ['React + PHP', 'web app', 'starter'] });
    const jobs = await callTool(ctx, 'sqlite_query', { app: root, sql: 'SELECT item, name FROM jobs JOIN customers ON customers.id = customer_id ORDER BY jobs.id' });
    expect(JSON.parse(jobs.content).rows).toEqual([{ item: 'Road bike: new chain', name: 'Ana Lopez' }, { item: 'Kettle: leaks at the base', name: 'Sam Reed' }]);
  });

  it('installs the starter whose agents are AI models, with the client as it is kept, and nothing for the check to say', async () => {
    const ctx = makeCtx();
    const installed = await callTool(ctx, 'softn_examples', { name: 'two-agents', install_to: 'apps' });
    expect(installed.isError).toBe(false);
    const [root] = findApps(ctx.vfs);
    expect(root).toBe('apps/Rock-Paper-Scissors');
    expect(checkProject(ctx.vfs, root)).toEqual([]);
    expect(ctx.vfs.readText(`${root}/oaiy-agents.js`).replaceAll('\r\n', '\n')).toBe(AGENTS_CLIENT.replaceAll('\r\n', '\n'));
    expect((await exampleCatalogue()).find((e) => e.slug === 'two-agents')).toMatchObject({ tags: ['AI agents', 'starter'] });
    const guide = await callTool(ctx, 'softn_docs', { topic: 'web-starters#AI agents' });
    expect(guide.isError).toBe(false);
    expect(guide.content).toContain('OaiyAgents.softn(softn)');
  });

  it('installs the fullstack-sqlite starter, validates it with XDB SQLite WASM, and round-trips .softn export', async () => {
    const ctx = makeCtx();
    const installed = await callTool(ctx, 'softn_examples', { name: 'fullstack-sqlite', install_to: 'apps' });
    expect(installed.isError).toBe(false);
    const [root] = findApps(ctx.vfs);
    expect(root).toBe('apps/SQLite-Tracker');
    expect(isSoftnApp(ctx.vfs, root)).toBe(true);
    expect(isWebApp(ctx.vfs, root)).toBe(true);
    expect(checkProject(ctx.vfs, root)).toEqual([]);
    expect(await validateAppDatabases(ctx.vfs, root)).toEqual([]);

    const checkRes = await callTool(ctx, 'softn_check', { app: root });
    expect(checkRes.isError).toBe(false);
    expect(checkRes.content).toContain('no problems found in the files');

    // Inspect schema and seeded rows directly via XDB SQLite WASM tools
    const listed = await callTool(ctx, 'sqlite_list_databases', { app: root });
    expect(listed.isError).toBe(false);
    const listedJson = JSON.parse(listed.content) as { databases: Array<{ name: string }>; sqlFiles: string[] };
    expect(listedJson.databases[0].name).toBe('app');
    expect(listedJson.sqlFiles).toContain('db/schema.sql');

    const schema = await callTool(ctx, 'sqlite_schema', { app: root });
    expect(schema.isError).toBe(false);
    const schemaJson = JSON.parse(schema.content) as { tables: Array<{ name: string; rowCount: number; columns: Array<{ name: string }> }> };
    expect(schemaJson.tables).toHaveLength(1);
    expect(schemaJson.tables[0].name).toBe('items');
    expect(schemaJson.tables[0].rowCount).toBe(2);
    expect(schemaJson.tables[0].columns.map((c) => c.name)).toEqual(['id', 'title', 'done', 'created_at']);

    // Query seeded rows
    const queried = await callTool(ctx, 'sqlite_query', {
      app: root,
      sql: 'SELECT id, title, done FROM items ORDER BY id',
    });
    expect(queried.isError).toBe(false);
    const qJson = JSON.parse(queried.content) as { rows: Array<{ title: string; done: number }> };
    expect(qJson.rows).toHaveLength(2);
    expect(qJson.rows[0].title).toContain('XDB SQLite');

    // Reject write statements in read-only sqlite_query
    const writeBlocked = await callTool(ctx, 'sqlite_query', {
      app: root,
      sql: "INSERT INTO items (title) VALUES ('nope')",
    });
    expect(writeBlocked.isError).toBe(true);
    expect(writeBlocked.content).toContain('read-only');

    // Execute DDL + parameterized DML through XDB SQLite WASM and persist binary .db to VFS
    const alterRes = await callTool(ctx, 'sqlite_execute', {
      app: root,
      sql: 'ALTER TABLE items ADD COLUMN priority INTEGER NOT NULL DEFAULT 1',
    });
    expect(alterRes.isError, alterRes.content).toBe(false);

    const execRes = await callTool(ctx, 'sqlite_execute', {
      app: root,
      sql: 'INSERT INTO items (title, done, priority) VALUES (?, 0, ?)',
      params: ['Ship Container v2 full-stack app', 3],
    });
    expect(execRes.isError, execRes.content).toBe(false);
    expect(JSON.parse(execRes.content)).not.toHaveProperty('note');
    const timed = await callTool(ctx, 'sqlite_execute', { app: root, sql: "CREATE TABLE visits (id INTEGER PRIMARY KEY, at TEXT DEFAULT CURRENT_TIMESTAMP)" });
    expect(JSON.parse(timed.content).note).toContain("SQLite's clock stands still here");
    const execJson = JSON.parse(execRes.content) as { file: string; bytes: number };
    expect(execJson.bytes).toBeGreaterThanOrEqual(4096);
    expect(ctx.vfs.exists(`/${root}/${execJson.file}`)).toBe(true);

    // Query back persisted binary .db file
    const afterExec = await callTool(ctx, 'sqlite_query', {
      app: root,
      sql: 'SELECT title, priority FROM items WHERE priority = ?',
      params: [3],
    });
    expect(afterExec.isError).toBe(false);
    const afterJson = JSON.parse(afterExec.content) as { rows: Array<{ title: string; priority: number }> };
    expect(afterJson.rows).toEqual([{ title: 'Ship Container v2 full-stack app', priority: 3 }]);

    // Export as .softn archive and re-import -> binary SQLite DB, backend, schema all preserved!
    const archive = buildSoftn(ctx.vfs, root);
    const imported = importSoftn(ctx.vfs, archive, 'SQLite-Tracker.softn', 'reimported');
    expect(ctx.vfs.exists(`/${imported.root}/backend/server.js`)).toBe(true);
    expect(ctx.vfs.exists(`/${imported.root}/db/schema.sql`)).toBe(true);
    expect(ctx.vfs.exists(`/${imported.root}/${execJson.file}`)).toBe(true);
    const reimportedQuery = await callTool(ctx, 'sqlite_query', {
      app: imported.root,
      sql: 'SELECT COUNT(*) AS n FROM items',
    });
    expect(reimportedQuery.isError).toBe(false);
    expect(JSON.parse(reimportedQuery.content).rows[0].n).toBe(3);
  });

  it('catches invalid backend config, missing SQL seeds, bad SQL syntax, and corrupt .db headers', async () => {
    const ctx = makeCtx();
    for (const [p, text] of SOFTN_FULLSTACK_SQLITE) {
      ctx.vfs.writeFile(`/bad/${p}`, text, { parents: true });
    }
    // 1. Bad SQL syntax caught by validateAppDatabases & softn_check
    ctx.vfs.writeFile('/bad/db/schema.sql', 'CREAT TABL broken (id INT);', { parents: true });
    const sqlFindings = await validateAppDatabases(ctx.vfs, 'bad');
    expect(sqlFindings).toContainEqual(expect.objectContaining({ level: 'error', file: 'db/schema.sql' }));

    // 2. Invalid backend runtime & missing entry caught by checkProject
    ctx.vfs.writeFile(
      '/bad/manifest.json',
      JSON.stringify({
        name: 'Bad',
        engine: 2,
        main: 'index.html',
        backend: { runtime: 'cobol', entry: 'backend/missing.cbl' },
        databases: [{ name: 'app', engine: 'sqlite', file: 'app.db', seedSql: 'db/missing.sql' }],
      }),
    );
    const projFindings = checkProject(ctx.vfs, 'bad');
    expect(projFindings).toContainEqual(expect.objectContaining({ level: 'error', message: expect.stringContaining('backend.runtime') }));
    expect(projFindings).toContainEqual(expect.objectContaining({ level: 'error', message: expect.stringContaining('backend.entry') }));
    expect(projFindings).toContainEqual(expect.objectContaining({ level: 'error', message: expect.stringContaining('seedSql') }));

    // 3. Corrupt .db header caught by checkProject
    ctx.vfs.writeFile('/bad/app.db', new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]));
    expect(checkProject(ctx.vfs, 'bad')).toContainEqual(expect.objectContaining({ level: 'error', file: 'app.db' }));

    // 4. PHP SSR Container v2 app with main: "index.php" recognized cleanly
    ctx.vfs.writeFile(
      '/phpapp/manifest.json',
      JSON.stringify({
        name: 'PHP SSR',
        engine: 2,
        main: 'index.php',
        backend: { runtime: 'php', entry: 'index.php' },
      }),
      { parents: true },
    );
    ctx.vfs.writeFile('/phpapp/index.php', '<?php echo "hello"; ?>', { parents: true });
    expect(isSoftnApp(ctx.vfs, 'phpapp')).toBe(true);
    expect(isWebApp(ctx.vfs, 'phpapp')).toBe(true);
    expect(checkProject(ctx.vfs, 'phpapp')).toEqual([]);
  });
});
