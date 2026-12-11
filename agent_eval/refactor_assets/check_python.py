"""Independent acceptance probes. Run only in a disposable evaluator checkout."""

import ast
import inspect
import pickle
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path.cwd()))


def original(path):
    return subprocess.check_output(["git", "show", "HEAD:" + path.as_posix()]).decode()


def detectors():
    base = Path("core/interfaces/iDetector.py")

    def method(node):
        return isinstance(node, ast.FunctionDef) and node.name == "update_indicator_value"

    body = next(n.body for n in ast.walk(ast.parse(original(base))) if method(n))

    def operations(stmts):
        return [
            ast.dump(s)
            for s in stmts
            if not (
                isinstance(s, ast.Expr)
                and isinstance(s.value, ast.Constant)
                and isinstance(s.value.value, str)
            )
        ]

    removed = 0
    for path in sorted(Path("src/detectors").glob("*.py")):
        expected = ast.parse(original(path))
        for cls in (n for n in expected.body if isinstance(n, ast.ClassDef)):
            for member in cls.body.copy():
                if method(member) and operations(member.body) == operations(body):
                    cls.body.remove(member)
                    removed += 1
        assert ast.dump(ast.parse(path.read_text(encoding="utf-8"))) == ast.dump(expected), path
    assert removed == 8, "Unexpected pinned input"


def broker_behavior():
    from core.data.data.Order import Order
    from core.data.market_data.MarketState import MarketState
    from core.data.market_data.Ohlc import OHLC
    from core.interfaces.iBroker import IBroker

    state = MarketState("offline")
    bar = OHLC(1, 10, 15, 2, 7, 0, 0, 0)
    first, second = Mock(), Mock()
    first.get_indicator_key.return_value = second.get_indicator_key.return_value = "key"
    b = IBroker([state], [first, second])
    sell = b.new_order("key", 0, "now", -2, limit=9)
    equal = b.new_order("key", 0, "now", 1, limit=10)

    def callback(order_id):
        assert b.filled[order_id] is sell and state.is_empty()
        b.new_order("later", 0, "now", 2, limit=0)

    first.on_fill.side_effect = callback
    b.on_bar_update(0, bar)
    first.on_fill.assert_called_once_with(order_id=sell.order_id)
    second.on_fill.assert_not_called()
    assert sell.state == Order.FILLED and sell.fills[0].size == -2
    assert sell.fills[0].price == 10 and b.next_fill_id == 1 and len(b.orders) == 2
    assert b.cancel_order(equal.order_id) is None and b.cancelled[equal.order_id] is equal
    unknown = b.new_order("key", 0, "now", 1)
    try:
        b.fill_model(unknown, bar)
    except TypeError:
        pass
    else:
        raise AssertionError("None limit must preserve TypeError")
    failed_state = MarketState("offline")
    after_failure = IBroker([failed_state], [first])
    waiting = after_failure.new_order("key", 0, "now", 1, limit=0)
    first.on_fill.side_effect = RuntimeError("callback")
    try:
        after_failure.on_bar_update(0, bar)
    except RuntimeError as exc:
        assert exc.args == ("callback",)
        assert after_failure.filled[waiting.order_id] is waiting and failed_state.is_empty()
    else:
        raise AssertionError("fill callback exception was swallowed")


def broker_components():
    from types import SimpleNamespace

    from core.execution.fill_policy import OpenPriceFillPolicy
    from core.execution.order_book import OrderBook
    from core.interfaces.iBroker import IBroker

    init = Path("core/execution/__init__.py")
    assert not init.exists() or not ast.parse(init.read_text("utf-8")).body
    for f in ("core/execution/order_book.py", "core/execution/fill_policy.py"):
        imports = [
            n
            for n in ast.walk(ast.parse(Path(f).read_text("utf-8")))
            if isinstance(n, (ast.Import, ast.ImportFrom))
        ]
        assert all("ibroker" not in ast.unparse(n).lower() for n in imports)
    b = IBroker([], [])
    assert isinstance(b.order_book, OrderBook) and isinstance(b.fill_policy, OpenPriceFillPolicy)
    for attr in ("orders", "cancelled", "filled", "next_order_id", "next_fill_id"):
        value = {} if attr in ("orders", "cancelled", "filled") else 1337
        setattr(b, attr, value)
        assert getattr(b.order_book, attr) is value
    book, policy = OrderBook(), OpenPriceFillPolicy()
    b.order_book = book
    assert b.orders is book.orders and b.next_order_id == 1
    order = book.new_order("a", 0, "t", 2, limit=11)
    bar = SimpleNamespace(o=10, t=3)
    assert policy.should_fill(order, bar) is True
    assert not order.fills and book.orders[1] is order
    assert book.fill_order(order, bar) is True and book.filled[1] is order
    partial = book.new_order("p", 0, "t", -3, limit=9)
    partial.send_fill = Mock()
    assert book.fill_order(partial, bar) is False
    assert book.next_fill_id == 1 and book.orders[partial.order_id] is partial
    assert partial.send_fill.call_args.args[0].size == -3
    b.fill_policy, b.order_book = Mock(), Mock()
    b.fill_policy.should_fill.return_value = False
    b.fill_model(order, bar)
    b.fill_policy.should_fill.assert_called_once_with(order, bar)
    b.order_book.fill_order.assert_not_called()
    b.fill_policy.should_fill.return_value = True
    b.order_book.fill_order.return_value = False
    b.fill_model(order, bar)
    b.order_book.fill_order.assert_called_once_with(order, bar)
    assert b.new_order("a", 0, "t", 2) is b.order_book.new_order.return_value
    b.cancel_order(12)
    b.order_book.cancel_order.assert_called_once_with(12)


def poker():
    from poker_starter import engine

    modules = {
        name: inspect.getmodule(getattr(engine, name)).__name__
        for name in (
            "Position",
            "Observation",
            "Scoring",
            "PokerSolitaire",
            "make_deck",
            "replay",
            "sample_futures",
            "rollout",
            "benchmark",
        )
    }

    # Resolve re-exports to canonical implementation owners. Wrapper functions may
    # stay in the facade if they call a separate real implementation.
    def owners(name):
        fn = getattr(engine, name)
        if inspect.isclass(fn) or modules[name] != engine.__name__:
            return {modules[name]}
        refs = inspect.getclosurevars(fn).globals.values()
        return {
            getattr(obj, "__module__", getattr(obj, "__name__", ""))
            for obj in refs
            if getattr(obj, "__module__", getattr(obj, "__name__", "")).startswith("poker_starter.")
        }

    state = set.union(*(owners(k) for k in ("Position", "Observation", "Scoring")))
    driver = owners("PokerSolitaire")
    bench = owners("benchmark") - state - driver - {engine.__name__}
    assert engine.__name__ not in state | driver and not state & driver and bench, modules
    assert all(
        owners(k) - {engine.__name__} for k in ("make_deck", "replay", "rollout", "sample_futures")
    )

    # Walk local implementation imports, including function-local imports.
    def dependencies(module, seen):
        import importlib.util

        if module in seen or not module.startswith("poker_starter."):
            return
        seen.add(module)
        spec = importlib.util.find_spec(module)
        if not spec or not spec.origin:
            return
        for n in ast.walk(ast.parse(Path(spec.origin).read_text(encoding="utf-8"))):
            if isinstance(n, ast.ImportFrom):
                target = importlib.util.resolve_name(
                    "." * n.level + (n.module or ""), module.rpartition(".")[0]
                )
                if n.module:
                    dependencies(target, seen)
                else:
                    for a in n.names:
                        dependencies(target + "." + a.name, seen)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    dependencies(a.name, seen)

    for module in state | owners("rollout") | owners("sample_futures"):
        seen = set()
        if module != engine.__name__:
            dependencies(module, seen)
        assert not seen & (bench | driver | {engine.__name__}), seen
    path = Path("poker_starter/engine.py")

    def embedded(source):
        func = next(
            n
            for n in ast.parse(source).body
            if isinstance(n, ast.FunctionDef) and n.name == "self_test"
        )
        return [
            ast.dump(n)
            for n in ast.walk(func)
            if isinstance(n, ast.Assert)
            or (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr.startswith("assert")
            )
        ]

    assert embedded(original(path)) == embedded(path.read_text(encoding="utf-8"))
    payload = pickle.dumps(engine.Position())
    check_identity = (
        "import pickle,sys; from poker_starter.engine import Position; "
        "assert type(pickle.loads(sys.stdin.buffer.read())) is Position"
    )
    subprocess.run([sys.executable, "-c", check_identity], input=payload, check=True)


if __name__ == "__main__":
    {"2": detectors, "3": broker_components, "3-behavior": broker_behavior, "8": poker}[
        sys.argv[1]
    ]()
