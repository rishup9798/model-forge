// Run from frontend/: node app/activity.check.mjs
import assert from "node:assert/strict";
import { SHOW_AFTER_MS, begin, task, visible } from "./activity.js";
import { call, download } from "./apiclient.js";

const soon = (ms = SHOW_AFTER_MS) => visible(performance.now() + ms);
const idle = { bar: false, card: null };
let fetches = 0, answer;
globalThis.fetch = (url, init) => new Promise((ok, no) => {
  fetches++; answer = { ok, no };
  init.signal?.addEventListener("abort", () => no(new DOMException("stopped", "AbortError")));
});

assert.equal(SHOW_AFTER_MS, 500);
const a = begin();
assert.deepEqual(visible(), idle);                              // a quick answer never flashes
assert.deepEqual(soon(), { bar: true, card: null });
const b = begin({ title: "Opening A…", note: "n" }), c = begin({ title: "Opening B…" });
assert.equal(soon().card.title, "Opening B…");                  // the newest card wins
c(); c();
assert.equal(soon(12_000).card.seconds, 12);
assert.equal(soon().card.title, "Opening A…");
a(); b();
assert.deepEqual(soon(), idle);
await assert.rejects(task({ title: "x" }, async () => { throw new Error("boom"); }), /boom/);
assert.deepEqual(soon(), idle);                                 // a failure clears the card

for (const [finish, error] of [[() => answer.ok(new Response("{}")), null],
                               [() => answer.ok(new Response('{"detail":"no"}', { status: 500 })), /no/],
                               [() => answer.no(new TypeError("down")), /Cannot reach/]]) {
  const req = call("/api/stats/run", {});
  assert.ok(soon().bar);
  finish();
  await (error ? assert.rejects(req, error) : req);
  assert.deepEqual(soon(), idle);
}
const ctl = new AbortController(), opening = call("/api/projects/a", undefined, undefined, ctl.signal);
ctl.abort();
await assert.rejects(opening, { name: "AbortError" });
assert.deepEqual(soon(), idle);

for (const path of ["/api/run?id=a", "/api/run/results?id=a", "/api/run/epochs?id=a", "/api/run/tuning?id=a",
                    "/api/train/space?id=a", "/api/train/suggest", "/api/plan"]) {
  const req = call(path);
  assert.deepEqual(soon(), idle, path);                         // background work shows nothing
  answer.ok(new Response("{}"));
  await req;
}
const del = call("/api/run?id=a", undefined, "DELETE");         // the same path, but the user clicked Delete
assert.ok(soon().bar);
answer.ok(new Response("{}"));
await del;

let saved = 0;
globalThis.document = { createElement: () => ({ click: () => saved++ }) };
fetches = 0;
const twice = [download("/api/report/pdf?id=a", "report.pdf"), download("/api/report/pdf?id=a", "report.pdf")];
assert.equal(soon().card.title, "Preparing report.pdf…");
answer.ok(new Response("x"));
await Promise.all(twice);
assert.deepEqual([fetches, saved, soon()], [1, 1, idle]);       // a double click saves one file
console.log("activity check passed");
