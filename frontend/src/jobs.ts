// Sigue un entrenamiento en segundo plano hasta que termina.
import { api, type Job } from './api';

const POLL_MS = 400;

/** Llama a onTick con cada estado y resuelve con el estado final. */
export function watchJob(id: string, onTick?: (j: Job) => void): { done: Promise<Job>; stop: () => void } {
  let timer: number | undefined;
  const done = new Promise<Job>((resolve, reject) => {
    timer = window.setInterval(async () => {
      try {
        const j = await api.job(id);
        onTick?.(j);
        if (j.state === 'queued' || j.state === 'running') return;
        window.clearInterval(timer);
        resolve(j);
      } catch (e) {
        window.clearInterval(timer);
        reject(e);
      }
    }, POLL_MS);
  });
  return { done, stop: () => window.clearInterval(timer) };
}
