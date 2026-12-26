import test from "node:test";
import assert from "node:assert/strict";
import { queryChunks, tokenize } from "../lib/query.js";

const rows = [
  { doc_id: "C-014", page: 1, title: "ERD ERS", text: "event related desynchronization ERD ERS basic principles" },
  { doc_id: "C-011", page: 1, title: "CSP", text: "common spatial pattern CSP motor imagery" },
  { doc_id: "C-017", page: 1, title: "artifact", text: "EEG artifact removal ICA" },
];

test("tokenize drops stop words", () => {
  assert.ok(!tokenize("the EEG based artifact").includes("the"));
});

test("query returns expected top doc", () => {
  assert.equal(queryChunks(rows, "ERD ERS desynchronization", 1)[0].row.doc_id, "C-014");
  assert.equal(queryChunks(rows, "CSP spatial filter", 1)[0].row.doc_id, "C-011");
  assert.equal(queryChunks(rows, "artifact ICA removal", 1)[0].row.doc_id, "C-017");
});
