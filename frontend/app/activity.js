// What the page is waiting for right now. apiclient.js reports every request here, so a
// new button is covered without doing anything; waits that can be long add a title, which
// activitybar.jsx shows as a card. No React in this file: activity.check.mjs runs it in Node.
export const SHOW_AFTER_MS = 500; // our starting point: a quicker answer shows nothing (no flash)

const running = new Set();
const listeners = new Set();
const changed = () => listeners.forEach((fn) => fn());

export function begin({ title = "", note = "" } = {}) {
  const item = { title, note, since: performance.now() };
  running.add(item);
  changed();
  return () => { if (running.delete(item)) changed(); };
}

// fn's result or error; the card is gone either way.
export async function task(info, fn) {
  const end = begin(info);
  try { return await fn(); } finally { end(); }
}

export function visible(now = performance.now()) {
  const shown = [...running].filter((r) => now - r.since >= SHOW_AFTER_MS);
  const top = shown.filter((r) => r.title).pop(); // the newest one the user started
  return {
    bar: shown.length > 0,
    card: top ? { title: top.title, note: top.note, seconds: Math.floor((now - top.since) / 1000) } : null,
  };
}

export const anyRunning = () => running.size > 0;

export function subscribe(fn) {
  listeners.add(fn);
  return () => { listeners.delete(fn); };
}
