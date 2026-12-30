import { useEffect, useRef, useState } from 'react';
import { api, type Job } from './api';
import { JobCard } from './JobCard';
import { NewJob } from './NewJob';

const money = new Intl.NumberFormat('en-US', { style: 'currency', currency: 'USD' });

export function App() {
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const [words, setWords] = useState('');
  const [problem, setProblem] = useState('');
  // What is in the search box now, and which reading of the list is the newest: an older answer that comes late is not shown.
  const search = useRef('');
  const newest = useRef(0);
  search.current = words;

  useEffect(() => {
    void run(async () => {});
  }, [words]);

  /** Do something on the server, then show what it holds now. Answers whether it worked. */
  async function run(work: () => Promise<unknown>): Promise<boolean> {
    try {
      await work();
    } catch (error) {
      setProblem((error as Error).message);
      return false;
    }
    const mine = ++newest.current;
    try {
      const found = await api.jobs(search.current);
      if (mine === newest.current) {
        setJobs(found);
        setProblem('');
      }
    } catch (error) {
      if (mine === newest.current) setProblem((error as Error).message);
    }
    return true;
  }

  const open = (jobs ?? []).filter((job) => job.status !== 'done');
  return (
    <main>
      <header>
        <h1>Repair Desk</h1>
        {jobs && <p>{`${open.length} open, worth ${money.format(open.reduce((sum, job) => sum + job.price, 0))}`}</p>}
      </header>
      <NewJob onAdd={(job) => run(() => api.add(job))} />
      {problem && <p className="problem" role="alert">{problem}</p>}
      <input type="search" aria-label="Search jobs" placeholder="Search jobs" value={words} onChange={(e) => setWords(e.target.value)} />
      {jobs?.length === 0 && <p className="empty">{words ? 'No job matches.' : 'No jobs yet. Add the first one above.'}</p>}
      <ul>
        {jobs?.map((job) => (
          <JobCard
            key={job.id}
            job={job}
            price={money.format(job.price)}
            onStatus={(status) => void run(() => api.setStatus(job.id, status))}
            onDelete={() => void run(() => api.remove(job.id))}
          />
        ))}
      </ul>
    </main>
  );
}
