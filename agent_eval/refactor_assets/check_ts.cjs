// Follow value references from the public paths using the repo's TypeScript compiler.
// Native tests check behavior. These probes check where reached domain operations live.
const fs = require("node:fs");
const path = require("node:path");
const cp = require("node:child_process");
const assert = require("node:assert/strict");
const ts = require(require.resolve("typescript", {paths: [process.cwd()]}));
const number = Number(process.argv[2]);
const dir = number === 1 ? "src/worker" : number === 7 ? "apps/server/src" : "packages/engine/src";
const filenames = number === 1 ? ["metadata-openai", "summary-openai", "question-openai"] :
  [{4: "lifecycle", 5: "betting", 6: "settlement", 7: "index"}[number]];
const roots = filenames.map(name => path.resolve(dir, name + ".ts"));
const program = ts.createProgram(roots, {
  module: ts.ModuleKind.NodeNext, moduleResolution: ts.ModuleResolutionKind.NodeNext,
  target: ts.ScriptTarget.ES2022, skipLibCheck: true
});
const checker = program.getTypeChecker();
const changed = new Set(cp.execFileSync("git", ["diff", "--cached", "--name-only", "-z", "HEAD"],
  {encoding: "utf8"}).split("\0").filter(Boolean).map(f => path.resolve(f)));
const printer = ts.createPrinter({removeComments: true});
function value(symbol) {
  return symbol && (symbol.flags & ts.SymbolFlags.Alias ? checker.getAliasedSymbol(symbol) : symbol);
}
function publicEntry(root, name) {
  const file = program.getSourceFile(root);
  const symbol = value(checker.getExportsOfModule(checker.getSymbolAtLocation(file))
    .find(s => s.name === name.split(".")[0]));
  let node = symbol?.valueDeclaration;
  if (name.includes(".")) node = node?.members?.find(n => n.name?.getText() === name.split(".")[1]);
  assert(node, "Missing export or method " + name);
  return node;
}
function reachable(root, name) {
  const owners = new Map(), visited = new Set();
  function follow(node) {
    if (!node || visited.has(node) ||
      !path.resolve(node.getSourceFile().fileName).startsWith(path.resolve(dir) + path.sep)) return;
    if (!node.body && !node.initializer && !ts.isClassDeclaration(node)) return;
    visited.add(node);
    const file = path.resolve(node.getSourceFile().fileName);
    if (!owners.has(file)) owners.set(file, []);
    // Method dispatch is followed at each property reference. Constructing a class
    // alone cannot supply evidence for unused methods.
    if (ts.isClassDeclaration(node)) {
      node.members.filter(n => ts.isConstructorDeclaration(n) || ts.isPropertyDeclaration(n)).forEach(follow);
      return;
    }
    const body = node.body ?? node.initializer;
    owners.get(file).push(printer.printNode(ts.EmitHint.Unspecified, body, node.getSourceFile()));
    function walk(n) {
      if (ts.isTypeNode(n)) return;
      if (ts.isIdentifier(n) || ts.isPrivateIdentifier(n)) {
        const decl = value(checker.getSymbolAtLocation(n))?.valueDeclaration;
        if (decl && decl !== n.parent && (ts.isFunctionDeclaration(decl) || ts.isMethodDeclaration(decl) ||
          ts.isClassDeclaration(decl) || ts.isVariableDeclaration(decl) || ts.isPropertyDeclaration(decl) ||
          ts.isPropertyAssignment(decl) || ts.isGetAccessorDeclaration(decl))) follow(decl);
      }
      ts.forEachChild(n, walk);
    }
    walk(body);
  }
  follow(publicEntry(root, name));
  const result = new Map([...owners].map(([file, nodes]) => [file, nodes.join("\n")]));
  result.visited = visited;
  return result;
}
function ensureAcyclic(file, stack = [], seen = new Set()) {
  if (stack.includes(file)) assert.fail("Runtime import cycle through " + path.basename(file));
  if (seen.has(file)) return;
  seen.add(file);
  const runtime = ts.transpileModule(fs.readFileSync(file, "utf8"), {compilerOptions: {
    module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022, verbatimModuleSyntax: true
  }}).outputText;
  for (const imp of ts.preProcessFile(runtime, true, true).importedFiles) {
    if (!imp.fileName.startsWith(".")) continue;
    const base = path.resolve(path.dirname(file), imp.fileName.replace(/\.js$/, ""));
    const next = [base + ".ts", path.join(base, "index.ts")].find(p => fs.existsSync(p));
    if (next && next.startsWith(path.resolve(dir) + path.sep)) ensureAcyclic(next, [...stack, file], seen);
  }
}
roots.forEach(p => ensureAcyclic(p));

function evidence(entries, markers, label, duplicate = markers) {
  let common;
  for (const entry of entries) {
    const code = reachable(roots[0], entry);
    const extracted = [...code].filter(([file]) => changed.has(file) && file !== roots[0]);
    const matches = markers.map(re => extracted.filter(([, text]) => re.test(text)).map(([file]) => file));
    assert(!duplicate.every(re => re.test(code.get(roots[0]) ?? "")),
      label + " still implemented in facade on " + entry);
    common = common === undefined ? matches : common.map((files,i) => files.filter(p => matches[i].includes(p)));
  }
  assert(common.every(files => files.length), "Missing shared, reachable " + label + " on " + entries.join(", "));
  // The first marker identifies the domain operation. Other operations in the
  // responsibility may reside in additional reachable modules.
  return common[0];
}
function distinct(groups, i = 0, picked = []) {
  return i === groups.length || groups[i].some(f => !picked.includes(f) && distinct(groups, i+1, [...picked,f]));
}
function transport() {
  const shared = path.resolve(dir, "openai-transport.ts");
  const api = ["requestDocumentMetadata", "requestDocumentSummary", "requestDocumentQuestion"];
  const symbols = ["localEndpoint", "classifyOpenAiFailure", "readBoundedBytes"];
  const mechanics = [/hostname/, /authentication/, /releaseLock/];
  for (let i = 0; i < roots.length; ++i) {
    const code = reachable(roots[i], api[i]);
    assert(code.has(shared), "Adapter does not reach transport: " + api[i]);
    for (const [k, name] of symbols.entries()) {
      const implementation = reachable(shared, name).get(shared) ?? "";
      assert(mechanics[k].test(implementation), "Missing shared behavior: " + name);
      assert(code.visited.has(publicEntry(shared, name)) && mechanics[k].test(code.get(shared)),
        "Shared behavior unreachable from " + api[i]);
      assert(!mechanics[k].test(code.get(roots[i]) ?? ""), "Adapter still owns " + name);
    }
  }
}
if (number === 1) transport();
if (number === 4) {
  const paths = ["createHand", "advanceUntilStable", "submitAction"];
  assert(distinct([
    evidence(paths, [/reveal-cards|revealDealtCardIds/, /throw /, /forced.contribution/i], "transition validation"),
    evidence(paths, [/card-dealt/, /card-burned/, /cards-revealed/], "card effects"),
    evidence(paths, [/normalizeRoundContributions/, /uncalled-chips-returned/], "chip effects")
  ]));
  evidence(paths, [/resolveHighShowdown/, /settleUncontested/], "settlement effects");
}
if (number === 5) assert(distinct([
  evidence(["startBettingRound", "getLegalBettingActions", "applyBettingAction"],
    [/pendingPlayerIds/, /lastActedWager/, /throw /], "round invariants", [/Acted state and last acted wager/]),
  evidence(["getLegalBettingActions", "applyBettingAction"], [/getWagerTargets/, /isRaiseReopened/], "legality"),
  evidence(["applyBettingAction"], [/commitChips/, /lastActedWager/], "action reduction"),
]));
if (number === 6) assert(distinct([
  evidence(["settlePots"], [/\.orderWinners\b/, /allocateTracks/, /typeof|Reflect\.apply/,
    /every tied winner|non-winner|duplicate winner/, /allocation|Allocation/], "policy capture"),
  evidence(["settlePots"], [/Math\.floor|[%]/, /winnerIds/, /amount/, /awards/], "award calculation")
]));
if (number === 7) {
  const sends = ["RoomManager.handleCommand", "RoomManager.bindSession", "RoomManager.unbindSession"];
  assert(distinct([
    evidence(["RoomManager.projectForSession", "RoomManager.projectCurrentActor", ...sends],
      [/projectHoldemTableForPlayer/, /availableGames/], "room projection"),
    evidence(sends, [/catch\s*[(\{]/, /broadcast|deliver|resync/i], "post-commit delivery",
      [/catch\s*\{\s*return resync(?:Result|Dispatch);/]),
  ]));
}
console.log("Structural checks passed for task " + number);
