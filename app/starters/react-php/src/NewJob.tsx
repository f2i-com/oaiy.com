import { useState, type FormEvent } from 'react';

const EMPTY = { customer: '', item: '', price: '' };

export function NewJob({ onAdd }: { onAdd: (job: typeof EMPTY) => Promise<boolean> }) {
  const [job, setJob] = useState(EMPTY);
  const [saving, setSaving] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    if (saving) return;
    setSaving(true);
    if (await onAdd(job)) setJob(EMPTY);
    setSaving(false);
  }

  return (
    <form onSubmit={submit}>
      <label>
        Customer
        <input value={job.customer} onChange={(e) => setJob({ ...job, customer: e.target.value })} />
      </label>
      <label>
        Item
        <input value={job.item} onChange={(e) => setJob({ ...job, item: e.target.value })} />
      </label>
      <label>
        Price
        <input type="number" min="0" step="0.01" value={job.price} onChange={(e) => setJob({ ...job, price: e.target.value })} />
      </label>
      <button type="submit" disabled={saving}>Add job</button>
    </form>
  );
}
