import test from "node:test";
import assert from "node:assert/strict";
import { apply } from "../lib/index.js";

test("core registers tools and service with a mock context", () => {
  const tools = [];
  const services = {};
  apply({ tools: { register: (t) => tools.push(t) }, provide: (n, v) => { services[n] = v; } }, { root: "/tmp" });
  assert.deepEqual(tools.map((t) => t.name).sort(), ["analagent_cost", "analagent_roles", "analagent_run", "analagent_status"]);
  assert.equal(typeof services.analagent.run, "function");
  assert.equal(typeof services.analagent.roles, "function");
  assert.equal(services.analagent.roles().roles.length, 5);
  assert.equal(tools[0].parameters.type, "object");
});
