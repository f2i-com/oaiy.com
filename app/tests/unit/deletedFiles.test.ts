import { describe, expect, it } from 'vitest';
import { forgetDeleted, keepDeleted } from '../../src/agent/tools';
import { NetGate } from '../../src/gate/netgate';
import { SandboxHost } from '../../src/sandbox/host';
import { Vfs } from '../../src/vfs/vfs';

describe('what a program deletes', () => {
  const project = () => {
    const vfs = new Vfs();
    vfs.writeFile('/data/weather.csv', 'city,temp\nLima,17\n', { parents: true });
    vfs.writeFile('/data/more/tides.csv', 'day,high\n', { parents: true });
    return { vfs, host: new SandboxHost(vfs, new NetGate(), 'sandbox_shell', 10_000) };
  };
  const kept = (vfs: Vfs, host: SandboxHost) => {
    const report: Record<string, unknown> = {};
    keepDeleted({ vfs }, report, host.changes);
    return report;
  };

  it('is kept until the request is done, and said to be, so that it can be put back as it was', async () => {
    const { vfs, host } = project();
    await host.call('fs.remove', ['/data', 'true']);
    expect(kept(vfs, host).deleted_kept).toContain('/.oaiy/deleted');
    expect(vfs.readText('/.oaiy/deleted/data/weather.csv')).toBe('city,temp\nLima,17\n');
    expect(vfs.exists('/.oaiy/deleted/data/more/tides.csv')).toBe(true);
    forgetDeleted(vfs);
    expect(vfs.exists('/.oaiy/deleted')).toBe(false);
    forgetDeleted(vfs);
  });

  it('is not kept where it is there again, was moved, or was the program\'s own', async () => {
    const { vfs, host } = project();
    await host.call('fs.rename', ['/data/weather.csv', '/data/away.csv']);
    await host.call('fs.rename', ['/data/away.csv', '/data/weather.csv']);
    await host.call('fs.write', ['/tmp.txt', 'x']);
    await host.call('fs.remove', ['/tmp.txt', 'false']);
    await host.call('fs.remove', ['/data/more/tides.csv', 'false']);
    await host.call('fs.write', ['/data/more/tides.csv', 'new']);
    expect(kept(vfs, host)).toEqual({});
    expect(vfs.exists('/.oaiy/deleted')).toBe(false);
  });
});
