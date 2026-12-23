// Search in the browser: the same embedding model and the same vectors as the server, without the
// keyword search and the reranker. web/check.mjs scores it on the same questions.

export const MODEL = "Xenova/bge-small-en-v1.5";
export const REVISION = "ea104dacec62c0de699686887e3f920caeb4f3e3";
const PREFIX = "Represent this sentence for searching relevant passages: ";
const SIZE = 384;

export async function loadEmbedder({ pipeline }, progress) {
  const extract = await pipeline("feature-extraction", MODEL, {
    revision: REVISION,
    dtype: "q8",
    progress_callback: progress,
  });
  return async (question) => {
    const output = await extract(PREFIX + question, { pooling: "cls", normalize: true });
    return output.data;
  };
}

export function rank(question, pieces, vectors, limit = 8) {
  const scored = pieces.map((piece) => {
    let score = 0;
    const start = piece.vector * SIZE;
    for (let i = 0; i < SIZE; i++) score += question[i] * vectors[start + i];
    return { piece, score };
  });
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, limit).map((s) => s.piece);
}

// A question that names a section gets that section first.
export function named(question, pieces) {
  const numbers = question.match(/\b\d-\d{3,4}\.\d{2,3}\b/g) ?? [];
  return pieces.filter((piece) => numbers.includes(piece.section)).slice(0, 3);
}
