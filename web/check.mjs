// Scores the page's own search on the test questions, with the files the page will load.
//   python -m web.build && cd web && npm install && npm run check

import { readFileSync } from "node:fs";
import * as transformers from "@huggingface/transformers";
import { loadEmbedder, named, rank } from "./find.js";

const FLOOR = 0.83;
const dist = new URL("./dist/", import.meta.url);
const read = (name) => JSON.parse(readFileSync(new URL(name, dist), "utf8"));
const vectors = new Int8Array(readFileSync(new URL("vectors.bin", dist)));
const questions = readFileSync(new URL("../evals/questions.jsonl", import.meta.url), "utf8")
  .trim()
  .split("\n")
  .map((line) => JSON.parse(line))
  .filter((q) => q.rules.length);

const holds = (piece, rule) => {
  const [, section, label] = rule.match(/^(\d-\d+\.\d+)(.*)$/);
  return (
    piece.section === section &&
    (!label || piece.labels.some((own) => own.toLowerCase().startsWith(label.toLowerCase())))
  );
};

const embed = await loadEmbedder(transformers);
const pieces = {};
const places = [];
const missed = [];
for (const q of questions) {
  pieces[q.edition] ??= read(`pieces-${q.edition}.json`);
  const found = [...named(q.question, pieces[q.edition]), ...rank(await embed(q.question), pieces[q.edition], vectors)];
  const place = found.slice(0, 8).findIndex((piece) => q.rules.some((rule) => holds(piece, rule)));
  places.push(place);
  if (place < 0) missed.push(q.question);
}
const share = (limit) => places.filter((p) => p >= 0 && p < limit).length / places.length;
const percent = (n) => `${Math.round(n * 100)}%`;
console.log(`${places.length} questions: first ${percent(share(1))}, top 3 ${percent(share(3))}, top 8 ${percent(share(8))}`);
console.log(`not in the top 8:\n  ${missed.join("\n  ")}`);
if (share(8) < FLOOR) {
  console.error(`below the floor of ${percent(FLOOR)}`);
  process.exit(1);
}
