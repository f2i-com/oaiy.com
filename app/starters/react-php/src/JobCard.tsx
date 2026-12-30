import type { Job, Status } from './api';

/** Each status: what it is called, and the button that moves the job on. */
const STATUS: Record<Status, { label: string; action: string; next: Status }> = {
  waiting: { label: 'Waiting', action: 'Start', next: 'working' },
  working: { label: 'In progress', action: 'Finish', next: 'done' },
  done: { label: 'Done', action: 'Reopen', next: 'waiting' },
};

export function JobCard({ job, price, onStatus, onDelete }: {
  job: Job;
  price: string;
  onStatus: (status: Status) => void;
  onDelete: () => void;
}) {
  const { label, action, next } = STATUS[job.status];
  const added = new Date(job.created_at).toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
  return (
    <li className={job.status}>
      <div>
        <strong>{job.item}</strong>
        <span>{`${job.customer} · added ${added}`}</span>
      </div>
      <span className="status">{label}</span>
      <span className="price">{price}</span>
      <button type="button" aria-label={`${action} ${job.item}`} onClick={() => onStatus(next)}>{action}</button>
      <button type="button" aria-label={`Delete ${job.item}`} onClick={onDelete}>Delete</button>
    </li>
  );
}
