---
name: graphify
description: Navigate the current repository's local code graph while implementing an issue.
---

The repository has a Graphify code graph. Use it for structural discovery, then
inspect the referenced source before editing. Ordinary source and test tools
remain available. Graph edges are evidence about relationships, not proof of
behavior or a substitute for tests. Preserve EXTRACTED/INFERRED confidence labels;
never invent a missing edge or treat a missing edge as proof of no dependency.

Use graph_lookup with operation def, callers, callees, importers, tests, or outline
for focused file:line results. Disambiguate symbols with Class.method or FILE:NAME.
Use graph_path for a directed call chain between two known symbols.
For a broad question, first use graph_lookup with operation vocabulary and a few
candidate terms; select only tokens returned from the graph's own vocabulary and
pass those to graph_query. An empty result means the graph did not answer the
question; inspect source or use a narrower query. Use ordinary text search for
literal strings, configuration values, comments, and behavior that bypasses a
shared helper. Do not assume a helper fix covers callers that do not use it.

Every response includes a graph revision and whether the checkout has changed
since that graph was built. After relevant edits, graph_refresh rebuilds from the
current source. Verify line locations against current files. Graph queries and
refresh are available throughout coding; refresh does not generate a plan.

The graph contains source and existing tests only. Build and query operations are
local and use no LLM. Use the provided graph tools; do not install other Graphify
integrations, fetch external context, enable semantic extraction, or create/read
saved answers, reflections, or historical plans. There is no memory across runs.
Run the existing repository tests. Do not generate tests or reproduction scripts.

Adapted for an unattended coding experiment from Graphify-Labs/graphify:
revision 0d369afe6710eb9dd22366fcca1ee28024083235 (graphifyy 0.9.127),
skills/graphify/SKILL.md and skills/graphify/references/query.md.
Source: https://github.com/Graphify-Labs/graphify/tree/0d369afe6710eb9dd22366fcca1ee28024083235/skills/graphify
This adapter uses code-only extraction and omits interactive setup, semantic
subagents, visualizations, and persistent learning from the upstream workflow.
