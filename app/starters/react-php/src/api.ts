export type Status = 'waiting' | 'working' | 'done';

export interface Job {
  id: number;
  customer: string;
  item: string;
  price: number;
  status: Status;
  created_at: string;
}

/** Ask backend/index.php. What it refuses is thrown, in the words it gave. */
async function ask<T>(method: string, path: string, body?: unknown): Promise<T> {
  const response = await fetch(`/api${path}`, {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const answer = await response.json();
  if (!response.ok) throw new Error(answer.error);
  return answer;
}

export const api = {
  jobs: async (words: string) => (await ask<{ jobs: Job[] }>('GET', `/jobs?q=${encodeURIComponent(words)}`)).jobs,
  add: (job: { customer: string; item: string; price: string }) => ask('POST', '/jobs', job),
  setStatus: (id: number, status: Status) => ask('PATCH', `/jobs/${id}`, { status }),
  remove: (id: number) => ask('DELETE', `/jobs/${id}`),
};
