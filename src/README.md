# Source layout

```
src/asa/
  core/     data reading, preprocessing, splitting, build, apply, assets, flow, storage
  tools/    feature extractors, classifiers and the tool registry
  agents/   sessions, message bus, roles, supervisor/coordinator, tool packs
  llm/      provider client
  ui/       service layer, HTTP/desktop shell, web assets, dialogs
  schemas/  JSON schemas for assets, bundles, proposals and flows
```

Entry points:

- `asa.cli` — the `asa` command line;
- `asa.ui.app` — the desktop shell (`asa-studio`);
- `asa.mcp_server` — the read-only MCP server.

The Python package keeps the internal name `asa` even though the product is
called EEGC.
