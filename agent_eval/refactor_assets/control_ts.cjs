// Evaluator-only positive controls. Extract the original mechanics at the pinned revision.
// The acceptance checker runs independently of these file and helper names.
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const ts = require(require.resolve("typescript", {paths: [process.cwd()]}));
const parse = (name, source) => ts.createSourceFile(name, source, ts.ScriptTarget.Latest, true);
const read = file => fs.readFileSync(file, "utf8").replaceAll("\r\n", "\n");
const write = (file, content) => fs.writeFileSync(file, content);

function piece(source, start, end) {
  const a = source.indexOf(start), b = source.indexOf(end, a + start.length);
  assert(a >= 0 && b > a, "Pinned control source differs at " + start);
  return source.slice(a, b);
}

// Move top-level declarations and generate the value/type imports they actually use.
function split(file, source, groups) {
  const root = path.basename(file, ".ts");
  const tree = parse(file, source);
  const bindings = new Map(), parts = new Map(), forwarded = [];
  const owner = name => Object.keys(groups).find(key => groups[key].includes(name)) ?? root;
  for (const node of tree.statements) {
    if (ts.isExportDeclaration(node)) {
      forwarded.push(node.getText(tree));
      continue;
    }
    if (ts.isImportDeclaration(node)) {
      const clause = node.importClause;
      assert(clause?.namedBindings && ts.isNamedImports(clause.namedBindings), node.getText());
      for (const imp of clause.namedBindings.elements) {
        bindings.set(imp.name.text, {from: node.moduleSpecifier.text,
          as: imp.getText().replace(/^type /, ""), type: clause.isTypeOnly || imp.isTypeOnly});
      }
      continue;
    }
    const name = node.name?.text ?? node.declarationList?.declarations[0].name.text;
    assert(name, node.getText());
    const group = owner(name);
    if (!parts.has(group)) parts.set(group, []);
    parts.get(group).push(node);
    const type = ts.isInterfaceDeclaration(node) || ts.isTypeAliasDeclaration(node);
    const from = "./" + group + ".js";
    bindings.set(name, {from, as: name, type});
    if (group !== root && node.modifiers?.some(m => m.kind === ts.SyntaxKind.ExportKeyword)) {
      forwarded.push("export " + (type ? "type " : "") + "{ " + name + ' } from "' + from + '";');
    }
  }
  for (const [group, nodes] of parts) {
    const names = new Set(), imports = new Map();
    function visit(n) {
      if (ts.isIdentifier(n) && !(ts.isPropertyAccessExpression(n.parent) && n.parent.name === n)) {
        names.add(n.text);
      }
      ts.forEachChild(n, visit);
    }
    nodes.forEach(visit);
    for (const name of names) {
      const b = bindings.get(name);
      if (!b || b.from === "./" + group + ".js") continue;
      if (!imports.has(b.from)) imports.set(b.from, []);
      imports.get(b.from).push((b.type ? "type " : "") + b.as);
    }
    const lines = [...imports].map(([from, fields]) => {
      const onlyTypes = fields.every(f => f.startsWith("type "));
      return (onlyTypes ? "import type" : "import") + " { "
        + fields.map(f => onlyTypes ? f.slice(5) : f).join(", ") + ' } from "' + from + '";';
    });
    if (group === root) lines.push(...forwarded);
    for (const n of nodes) {
      const decl = n.getText(tree);
      lines.push(group === root || decl.startsWith("export ") ? decl : "export " + decl);
    }
    write(path.join(path.dirname(file), group + ".ts"), lines.join("\n\n") + "\n");
  }
}

function transport() {
  const dir = "src/worker/";
  const shared = ["errorFields", "classifyOpenAiFailure", "localEndpoint"];
  for (const name of ["metadata", "summary", "question"]) {
    const file = dir + name + "-openai.ts";
    let src = read(file);
    const tree = parse(file, src);
    const funcs = shared.map(k => tree.statements.find(n => n.name?.text === k).getText(tree));
    const stream = piece(src, "  const reader = response.body.getReader();", "    offset += chunk.byteLength;\n  }")
      + "    offset += chunk.byteLength;\n  }";
    if (name === "metadata") {
      write(dir + "openai-transport.ts", 'import { IntegrationError } from "./integration-errors.js";\n'
        + funcs.map((f, i) => (i ? "export " : "") + f).join("\n\n")
        + "\nexport async function readBoundedBytes(body: ReadableStream<Uint8Array>, maximumBytes: number, status: number) {\n"
        + stream.replace("response.body.getReader()", "body.getReader()").replaceAll("response.status", "status")
        + "\n  return bytes;\n}\n");
    }
    funcs.forEach(f => {src = src.replace(f, "");});
    src = src.replace(stream, "  const bytes = await readBoundedBytes(response.body, maximumBytes, response.status);");
    write(file, 'import { localEndpoint, classifyOpenAiFailure, readBoundedBytes } from "./openai-transport.js";\n' + src);
  }
}

function lifecycle() {
  const file = "packages/engine/src/lifecycle.ts";
  let src = read(file);
  const normalization = piece(src, '  if (effects.some((effect) => effect.type === "normalize-round-contributions"))', "  if (transition.currentActorId !== null) {");
  const deal = piece(src, '  for (const effect of effects) {\n    if (effect.type !== "deal-card"', '  if (effects.some((effect) => effect.type === "rebuild-pots"))');
  const settle = piece(src, '  if (effects.some((effect) => effect.type === "rebuild-pots"))', '  return {\n    ...hand,\n    players,\n    deck: { remainingCards }');
  const generic = "<TVariant extends VariantTypes>";
  const args = "hand: HandState<TVariant>, transition: VariantTransition<TVariant[\"state\"]>, effects: readonly EngineEffect[], "
    + "players: readonly HandPlayerState[], remainingCards: HandState<TVariant>[\"deck\"][\"remainingCards\"][number][], "
    + "dealtCards: DealtCard[], events: HandEvent<TVariant[\"config\"], TVariant[\"action\"]>[], sequence: number";
  const params = args;
  const pass = "hand, transition, effects, players, remainingCards, dealtCards, events, sequence";
  src = src.replace(normalization, "  ({ players, sequence } = normalizeEffects(" + pass + "));\n")
    .replace(deal, "  sequence = cardEffects(" + pass + ", validated);\n")
    .replace(settle, "  ({ players, pots, settlement } = chipEffects(" + pass + ", pots, settlement));\n");
  src += "\nfunction normalizeEffects" + generic + "(" + params + ") {\n" + normalization + "  return {players, sequence};\n}\n";
  src += "\nfunction cardEffects" + generic + "(" + params + ", validated: ValidatedTransition) {\n" + deal + "  return sequence;\n}\n";
  src += "\nfunction chipEffects" + generic + "(" + params
    + ', pots: HandState<TVariant>["pots"], settlement: HandState<TVariant>["settlement"]) {\n'
    + settle + "  return {players, pots, settlement};\n}\n";
  split(file, src, {
    "transition-errors": ["InvalidVariantTransitionError", "effectFailure"],
    "transition-validation": ["assertPlayersValid", "samePlayerSet", "assertPlayerTransitionsValid", "ValidatedTransition",
      "snapshotRevealDealtCardIds", "assertTransitionValid"],
    "card-effects": ["cardEffects"], "chip-effects": ["normalizeEffects", "chipEffects"]
  });
}

function betting() {
  const file = "packages/engine/src/betting.ts";
  let src = read(file);
  const a = src.indexOf("  let nextActorPlayer = actor;");
  assert(a > 0);
  src = src.slice(0, a) + "  return reduce(input, actorIndex, actor, legal, previousWager, wagerClassification);\n}\n"
    + "function reduce(input: ApplyBettingActionInput, actorIndex: number, actor: HandPlayerState, legal: readonly LegalBettingAction[], "
    + 'previousWager: ChipAmount, wagerClassification: {readonly legalKind: "full" | "short-all-in"} | null): BettingActionResult {\n'
    + src.slice(a);
  split(file, src, {
    "bet-common": ["BettingActionError", "isActionCapable", "hasOpponentCapableOfResponding", "isNonFoldedParticipant",
      "greatestActualCommitment", "freezePlayerState", "freezeRound", "requiredPendingPlayerIds", "completionReason"],
    "round-validation": ["samePlayerIds", "assertUniquePlayers", "assertRoundCompatibility"],
    "wager-planning": ["assertWagerTargets", "getLegalBettingActions", "legalWagerSubmission", "submissionIsLegal"],
    "round-reduction": ["reduce", "nextActor", "assertWagerClassification"]
  });
}

function settlement() {
  const file = "packages/engine/src/settlement.ts";
  let src = read(file);
  const decision = piece(src, "    const allocationSnapshot = ", "    const trackSettlements = ");
  src = src.replace(decision, "    const allocationAmounts = allocate(policy, allocationContext, pot, resolvedTracks, configuredTrackIds);\n");
  src += "\nfunction allocate(policy: SettlementPolicySnapshot, allocationContext: TrackAllocationContext, pot: Pot, "
    + "resolvedTracks: readonly ResolvedTrackWinners[], configuredTrackIds: ReadonlySet<EvaluationTrackId>) {\n"
    + decision + "    return allocationAmounts;\n}\n";
  split(file, src, {
    "settlement-common": ["assertNonEmptyIdentifier", "assertPlayerIdentifier", "sumChips"],
    "policy-boundary": ["allocate", "SettlementPolicySnapshot", "snapshotArray", "snapshotSettlementPolicy",
      "snapshotTrackAllocations", "validatePolicy", "validateOddChipOrder", "validateAllocations"],
    "award-calculation": ["comparePlayerIds", "freezeAwards", "aggregateAwards", "validatePots", "validateEvaluation",
      "resolveWinners", "settleTrack", "settleUncontestedPot", "settlePots"]
  });
}

function rooms() {
  const file = "apps/server/src/index.ts";
  let src = read(file);
  const command = piece(src, "  try {\n    const requesterView = projectRoom(runtime, playerId);", "\n}\n\nexport class RoomManager");
  src = src.replace(command, '  return deliver(runtime, playerId, (view, broadcasts) => Object.freeze({response: Object.freeze({ok: true as const, status: "applied" as const, revision, view: view!}), broadcasts}), resyncDispatch);');
  src = src.replace(/try \{\s*return Object\.freeze\(\{\s*status: "applied",\s*revision: runtime\.revision,\s*view: projectRoom\(runtime, playerId\),\s*broadcasts: broadcastsFor\(runtime\),\s*\}\);\s*\} catch \{\s*return resyncResult;\s*\}/,
    'return deliver(runtime, playerId, (view, broadcasts) => Object.freeze({status: "applied" as const, revision: runtime.revision, view: view!, broadcasts}), resyncResult);');
  src = src.replace(/try \{\s*return Object\.freeze\(\{\s*status: "applied",\s*revision,\s*(view: projectRoom\(runtime, playerId\),\s*)?broadcasts: broadcastsFor\(runtime\),\s*\}\);\s*\} catch \{\s*return resyncResult;\s*\}/g,
    (_, view) => 'return deliver(runtime, ' + (view ? "playerId" : "undefined")
      + ', (view, broadcasts) => Object.freeze({status: "applied" as const, revision, '
      + (view ? "view: view!, " : "") + 'broadcasts}), resyncResult);');
  src += "\nfunction deliver<T, R>(state: RoomProjectionState, viewer: PlayerId | undefined, "
    + "success: (view: RoomView | undefined, broadcasts: readonly RoomBroadcast[]) => T, fallback: R): T | R {\n"
    + "  try { return success(viewer === undefined ? undefined : projectRoom(state, viewer), broadcastsFor(state)); }\n"
    + "  catch { return fallback; }\n}\n";
  assert.equal(src.match(/return deliver\(/g).length, 4);
  split(file, src, {
    "room-projection": ["RoomProjectionState", "projectRoom", "projectLegalAction", "broadcastsFor", "projectCurrentActorFromRoom"],
    "room-delivery": ["deliver", "appliedResyncRequired", "appliedResyncDispatch"]
  });
}

({1: transport, 4: lifecycle, 5: betting, 6: settlement, 7: rooms})[process.argv[2]]();
