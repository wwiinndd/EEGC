import test from "node:test";
import assert from "node:assert/strict";
import { bundleHash, bundlePayload, canonicalJson } from "../lib/hash.js";

const base = {
  schema: "asset_bundle/v1",
  id: "AB-EXAMPLE",
  kind: "mixed",
  parent_bundles: [],
  generated_by: "human",
  generation_phase: "G",
  source_refs: ["C-000"],
  data_scope: [],
  assets: [{
    id: "example-asset",
    type: "knowledge",
    path: "schemas/examples/asset.txt",
    sha256: "7bc70a5831c5711ee78ea1bea048a8b0d8f7ac861646cbd084f421d0b2e4065f",
    license: "CC0-1.0",
  }],
  review: { status: "approved", reviewer: "human", reviewed_at: "2026-11-03T10:00:00+08:00" },
};

test("bundle hash matches Python resolver fixture", () => {
  assert.equal(bundleHash(base), "sha256:a9e8104708f13147de429b4ff2104842f036f7518caba2363ced798141795732");
});

test("review status changes hash", () => {
  const draft = structuredClone(base);
  draft.review.status = "draft";
  assert.notEqual(bundleHash(draft), bundleHash(base));
});

test("asset order does not change hash", () => {
  const a = structuredClone(base);
  a.assets.push({ ...a.assets[0], id: "z-asset" });
  const b = structuredClone(a);
  b.assets.reverse();
  assert.equal(bundleHash(a), bundleHash(b));
});

test("canonical json sorts keys", () => {
  assert.equal(canonicalJson({ b: 1, a: 2 }), '{"a":2,"b":1}');
  assert.equal(bundlePayload(base).review.status, "approved");
});
