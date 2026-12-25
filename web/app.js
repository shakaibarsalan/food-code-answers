import { loadEmbedder, named, rank } from "./find.js";

const LIBRARY = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const $ = (id) => document.getElementById(id);
const cache = new Map();
const load = (name) => {
  if (!cache.has(name)) {
    const wanted = fetch(name).then((r) => {
      if (!r.ok) throw new Error(`${name}: ${r.status}`);
      return name.endsWith(".bin") ? r.arrayBuffer().then((b) => new Int8Array(b)) : r.json();
    });
    wanted.catch(() => cache.delete(name));
    cache.set(name, wanted);
  }
  return cache.get(name);
};

const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c != null));
  return node;
};

const meta = await load("editions.json");
const EDITIONS = meta.editions.map(([name]) => name); // oldest first
const TITLES = Object.fromEntries(meta.editions);
const { answers, model } = await load("answers.json");
const isStatic = location.hostname.endsWith("github.io"); // no API there, only files
const server = isStatic ? null : await fetch("health").then((r) => (r.ok ? r.json() : null), () => null);
const plain = (text) => text.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
const edition = () => document.querySelector("input[name=edition]:checked").value;
let turn = 0; // only the latest question may write to the page

// ---- asking

$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  ask($("question").value.trim());
});

document.querySelectorAll("input[name=edition]").forEach((input) =>
  input.addEventListener("change", () => {
    if (!$("reply").hidden) ask($("asked").dataset.question);
  }),
);

const examples = answers.filter((a) => a.example !== null && isMain(a)).sort((a, b) => a.example - b.example);
for (const item of examples) {
  const button = el("button", { type: "button", textContent: item.question });
  button.addEventListener("click", () => {
    document.querySelector(`input[name=edition][value="${item.edition}"]`).checked = true;
    $("question").value = item.question;
    ask(item.question);
  });
  $("examples").append(button);
}

function isMain(item) {
  const same = answers.filter((a) => a.question === item.question);
  return item === (same.find((a) => a.edition === "2026") ?? same[0]);
}

async function ask(question) {
  if (question.length < 3) return;
  const mine = ++turn;
  const chosen = edition();
  $("reply").hidden = false;
  $("asked").textContent = `${question} (${TITLES[chosen]})`;
  $("asked").dataset.question = question;
  $("rules").replaceChildren();
  $("answer").replaceChildren(el("p", { className: "kind", textContent: "Looking..." }));
  $("reply").scrollIntoView({ block: innerWidth < 700 ? "start" : "nearest", behavior: calm() ? "auto" : "smooth" });
  try {
    const recorded = answers.find((a) => plain(a.question) === plain(question) && a.edition === chosen);
    if (recorded) await showAnswer(recorded, chosen, mine, about(recorded));
    else if (server) await askServer(question, chosen, mine);
    else await showClosest(question, chosen, mine);
  } catch (error) {
    if (mine !== turn) return;
    console.error(error);
    $("answer").replaceChildren(
      el("p", { className: "kind", textContent: "The search could not load. Check the connection and try again." }),
    );
  }
}

function about(recorded) {
  if (recorded.result === "right") return `Recorded answer from ${model}. It passed the test below.`;
  const why = { wrong: "wrong", "gave up": "a miss, because the Food Code does cover this" }[recorded.result];
  return `Recorded answer from ${model}. The test below marks it as ${why ?? "right, but citing another rule than expected"}.`;
}

const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

async function askServer(question, chosen, mine) {
  const reply = await fetch("ask", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ question, edition: chosen }),
  });
  if (!reply.ok) return showClosest(question, chosen, mine);
  const data = await reply.json();
  const answer = { ...data, rules: data.rules.map((r) => r.rule) };
  await showAnswer(answer, chosen, mine, `Answered by ${server.model.split("/").pop()} in ${(data.took_ms / 1000).toFixed(1)} s.`);
}

async function showClosest(question, chosen, mine) {
  const say = (text) => mine === turn && $("answer").replaceChildren(el("p", { className: "kind", textContent: text }));
  const [pieces, vectors] = await Promise.all([load(`pieces-${chosen}.json`), load("vectors.bin")]);
  let found = named(question, pieces);
  if (!found.length) {
    say("Loading the search model, 34 MB, only the first time...");
    cache.has("embedder") || cache.set("embedder", import(LIBRARY).then((library) => loadEmbedder(library)));
    let embed;
    try {
      embed = await cache.get("embedder");
    } catch (error) {
      cache.delete("embedder");
      throw error;
    }
    found = rank(await embed(question), pieces, vectors, 3);
  }
  if (mine !== turn) return;
  say(
    "These are the closest rules. This page has no language model behind it, so for your own questions it " +
      "finds the rule and leaves the reading to you. The example questions show full answers.",
  );
  await showRules(found.map((p) => p.section + (p.labels[0] ?? "")), chosen, mine);
}

async function showAnswer(item, chosen, mine, kind) {
  if (mine !== turn) return;
  $("answer").replaceChildren(
    el("p", { className: "text", textContent: item.text }),
    el("p", { className: "kind", textContent: kind }),
    ...item.notes.map((note) => el("p", { className: "note", textContent: note })),
  );
  await showRules(item.rules, chosen, mine);
}

// ---- rules

async function showRules(rules, chosen, mine) {
  const sections = await load(`rules-${chosen}.json`);
  const cards = [];
  const bySection = new Map();
  for (const rule of rules) {
    const { section, label } = split(rule, sections);
    if (section) bySection.set(section, [...(bySection.get(section) ?? []), label]);
  }
  for (const [section, labels] of bySection) cards.push(card(section, labels, chosen));
  if (mine !== turn) return;
  $("rules").replaceChildren(...cards.map((c) => c.node));
  cards.forEach((c) => c.ready());
}

function split(rule, sections) {
  const match = rule.match(/(\d-\d{3,4}\.\d{2,3})(.*)/);
  const byNumber = match && sections.find((s) => s.id === match[1]);
  if (byNumber) return { section: byNumber, label: match[2].trim() };
  const definitions = sections.find((s) => s.id === "1-201.10");
  const term = `"${rule.replace(/["“”]/g, "").trim().toLowerCase()}"`;
  const part = definitions.parts.find(([label]) => label.toLowerCase() === term);
  return part ? { section: definitions, label: part[0] } : {};
}

function card(section, labels, chosen) {
  let parts = section.parts;
  if (section.id === "1-201.10") parts = parts.filter(([label]) => labels.some((l) => label.startsWith(l)));
  const cited = (label) => labels.some((l) => l && label.toLowerCase().startsWith(l.toLowerCase()));
  const whole = section.id === "1-201.10" || !parts.some(([label]) => cited(label));
  const body = el("div", { className: "body", tabIndex: 0 });
  let first = null;
  for (const [label, caption, text] of parts) {
    const own = label.match(/\((\w+)\)$/)?.[0] ?? "";
    const deep = Math.max(0, (label.match(/\(/g) ?? []).length - 1);
    const [head, ...rest] = text.split("\n");
    const line = el("p", {}, el("span", { textContent: [caption && `${caption}:`, own, clean(head)].filter(Boolean).join(" ") }));
    line.style.setProperty("--deep", deep);
    if (!whole && cited(label)) {
      line.firstChild.className = "cited";
      first ??= line;
    }
    body.append(line, ...table(rest));
  }
  const page = section.parts.find(([label]) => cited(label))?.slice(3) ?? [];
  const source = meta.sources[page[1] || chosen.replace("-amended", "")];
  const number = page[0] || section.page;
  const link = el("a", { href: `${source.url}#page=${number}`, textContent: source.title });
  const node = el(
    "article",
    { className: "rule" },
    el("h3", { textContent: `${section.id} ${section.title.replace(/\.$/, "")}` }),
    el("p", { className: "where" }, link, `, page ${number} of the PDF`),
    body,
  );
  const others = EDITIONS.filter((name) => name !== chosen);
  const ready = () => {
    if (first) body.scrollTop = first.offsetTop - body.offsetTop - 14;
    compare(section, labels, others).then((found) => node.append(...found), console.error);
  };
  return { node, ready };
}

const clean = (text) => text.replace(/\s*\[(P|Pf|C)\]/g, "");

function table(lines) {
  const out = [];
  let rows = null;
  for (const line of lines) {
    if (line.includes(" | ")) {
      if (!rows) out.push((rows = el("table")));
      rows.append(el("tr", {}, ...line.split(" | ").map((cell) => el("td", { textContent: cell }))));
    } else {
      rows = null;
      out.push(el("p", { textContent: clean(line) }));
    }
  }
  return out;
}

// ---- the same rule in the other editions

const NUMBERS = { one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10 };
const words = (text) => clean(text).replaceAll("\n", " \n ").split(/ +/).filter(Boolean); // line breaks stay
const same = (a, b) => [a, b].map((list) => list.map(key).filter((k) => k.trim()).join(" ")).every((t, _, all) => t === all[0]);
const key = (word) => {
  if (word === "\n") return word;
  const bare = word.toLowerCase().replace(/[^a-z0-9°%.<>≤≥/-]/g, "").replace(/\.$/, "");
  return String(NUMBERS[bare] ?? bare);
};

function textOf(section, labels) {
  const wanted = labels.filter(Boolean);
  const parts = section.parts.filter(([label]) => !wanted.length || wanted.some((l) => label.startsWith(l)));
  return parts.map(([label, , text]) => `${label.match(/\((\w+)\)$/)?.[0] ?? ""} ${text}`.trim()).join("\n");
}

async function compare(section, labels, others) {
  const own = words(textOf(section, labels));
  const found = [];
  for (const name of others) {
    const there = (await load(`rules-${name}.json`)).find((s) => s.id === section.id);
    const theirs = there ? words(textOf(there, labels)) : [];
    const title = TITLES[name];
    if (!theirs.length) {
      found.push(el("p", { className: "other", textContent: `Not in the ${title}.` }));
    } else if (same(own, theirs)) {
      found.push(el("p", { className: "other", textContent: `Same in the ${title}.` }));
    } else {
      const box = el("div");
      for (const [kind, text] of diff(theirs, own)) {
        box.append(kind === "same" ? `${text} ` : el(kind, { textContent: text }), kind === "same" ? "" : " ");
      }
      box.className = "changes";
      const hint = "Struck out: only there. Green: only in the edition above.";
      const summary = el("summary", { textContent: `Reads differently in the ${title}` });
      found.push(el("details", { className: "other" }, summary, el("p", { className: "kind", textContent: hint }), box));
    }
  }
  return found;
}

function diff(a, b) {
  const x = a.map(key);
  const y = b.map(key);
  const best = Array.from({ length: x.length + 1 }, () => new Uint16Array(y.length + 1));
  for (let i = x.length - 1; i >= 0; i--)
    for (let j = y.length - 1; j >= 0; j--)
      best[i][j] = x[i] === y[j] ? best[i + 1][j + 1] + 1 : Math.max(best[i + 1][j], best[i][j + 1]);
  const out = [];
  const push = (kind, word) => {
    if (out.at(-1)?.[0] === kind) out.at(-1)[1] += ` ${word}`;
    else out.push([kind, word]);
  };
  let [i, j] = [0, 0];
  while (i < x.length || j < y.length) {
    if (i < x.length && j < y.length && x[i] === y[j]) push("same", b[j]), i++, j++;
    else if (i < x.length && (j === y.length || best[i + 1][j] >= best[i][j + 1])) push("del", a[i++]);
    else push("ins", b[j++]);
  }
  return out;
}

// ---- every test question

const LABELS = {
  right: "Right",
  wrong: "Wrong",
  "wrong rule": "Right, other rule",
  "gave up": "Gave up",
  "made up": "Made up",
};

function results() {
  const count = (kind) => answers.filter((a) => a.result === kind).length;
  const fresh = answers.filter((a) => !a.tuned);
  const passed = fresh.filter((a) => a.result === "right").length;
  $("score").textContent =
    `The project comes with ${answers.length} test questions. Code marks the answers, not another model: the number ` +
    `or the yes or no has to be right, and so does the rule cited. ${count("right")} of ${answers.length} pass, ` +
    `and ${passed} of the ${fresh.length} I kept aside until the end. ` +
    "Here is every one, including the misses.";
  const kinds = ["all", ...Object.keys(LABELS).filter((kind) => count(kind))];
  for (const kind of kinds) {
    const text = kind === "all" ? `All ${answers.length}` : `${LABELS[kind]} ${count(kind)}`;
    const button = el("button", { type: "button", textContent: text });
    button.setAttribute("aria-pressed", kind === "all");
    button.addEventListener("click", () => {
      $("filters").querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b === button));
      fill(kind);
    });
    $("filters").append(button);
  }
  fill("all");
}

function fill(kind) {
  const shown = answers.filter((a) => kind === "all" || a.result === kind);
  $("table").tBodies[0].replaceChildren(
    ...shown.map((a) => {
      const row = el(
        "tr",
        {},
        el("td", {}, a.question, el("br"), el("small", { textContent: TITLES[a.edition].replace("Food Code ", "") })),
        el("td", { textContent: a.text }),
        el("td", { textContent: a.rules.join(", ") || "none" }),
        el("td", { textContent: LABELS[a.result] }),
      );
      row.dataset.result = a.result;
      return row;
    }),
  );
}

results();
