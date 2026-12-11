"""Known-good transformations of the frozen sources, for use only in a grading checkout."""

import ast
import sys
import textwrap
from pathlib import Path


def detectors():
    names = ["bar_agg", "hh", "high_low_diff", "ll", "roc_ema", "rth", "sl", "sma"]
    for name in names:
        path = Path(f"src/detectors/{name}_detector.py")
        source = path.read_text(encoding="utf-8")
        method = next(
            n
            for n in ast.walk(ast.parse(source))
            if isinstance(n, ast.FunctionDef) and n.name == "update_indicator_value"
        )
        lines = source.splitlines(keepends=True)
        del lines[method.lineno - 1 : method.end_lineno]
        path.write_text("".join(lines), encoding="utf-8")


def broker():
    path = Path("core/interfaces/iBroker.py")
    source = path.read_text(encoding="utf-8")
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef))
    functions = {n.name: ast.get_source_segment(source, n) for n in cls.body}
    execution = Path("core/execution")
    execution.mkdir()
    book = """from core.data.data.Fill import Fill
from core.data.data.Order import Order

class OrderBook:
    def __init__(self):
        self.next_order_id = self.next_fill_id = 1
        self.orders, self.filled, self.cancelled = {}, {}, {}
"""
    for name in ["new_order", "cancel_order"]:
        book += "\n    " + functions[name] + "\n"
    fill = functions["fill_model"]
    action = fill[fill.index("            f = Fill") : fill.index("                for detector")]
    book += (
        "\n    def fill_order(self, order, bar):\n"
        + textwrap.indent(textwrap.dedent(action), "        ")
        + "            return True\n        return False\n"
    )
    (execution / "order_book.py").write_text(book, encoding="utf-8")
    condition = fill[fill.index("        isShort") : fill.index("        if condition:")]
    (execution / "fill_policy.py").write_text(
        "class OpenPriceFillPolicy:\n    def should_fill(self, order, bar) -> bool:\n"
        + condition
        + "        return condition\n",
        encoding="utf-8",
    )
    start = source[: source.index("        self.next_order_id = 1")]
    facade = (
        "from core.execution.order_book import OrderBook\n"
        "from core.execution.fill_policy import OpenPriceFillPolicy\n"
        + start
        + "        self.order_book = OrderBook()\n        self.fill_policy = OpenPriceFillPolicy()\n"
    )
    for attr in ["next_order_id", "next_fill_id", "orders", "filled", "cancelled"]:
        facade += (
            f"\n    @property\n    def {attr}(self):\n        return self.order_book.{attr}\n"
            f"\n    @{attr}.setter\n    def {attr}(self, value):\n        self.order_book.{attr} = value\n"
        )
    facade += "\n    " + functions["new_order"].split("        assert ")[0]
    facade += "        return self.order_book.new_order(key, req_id, t, size, pre_price, limit)\n"
    facade += "\n    def cancel_order(self, order_id: int):\n        self.order_book.cancel_order(order_id)\n"
    facade += "\n    def fill_model(self, order: Order, bar: OHLC):\n"
    facade += "        if self.fill_policy.should_fill(order, bar) and self.order_book.fill_order(order, bar):\n"
    facade += textwrap.indent(
        textwrap.dedent(fill[fill.index("                for detector") :]), "            "
    )
    path.write_text(facade + "\n\n    " + functions["on_bar_update"] + "\n", encoding="utf-8")


def poker():
    path = Path("poker_starter/engine.py")
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines(keepends=True)
    owners, chunks = {}, {k: [] for k in ("state", "driver", "experiments", "engine")}
    dependencies = {k: set() for k in chunks}
    imports = []
    for node in ast.parse(source).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports.append(ast.get_source_segment(source, node))
            continue
        if isinstance(node, ast.Expr):
            continue
        if isinstance(node, ast.If):
            chunks["engine"].append(ast.get_source_segment(source, node))
            continue
        name = (
            node.name
            if hasattr(node, "name")
            else (node.target.id if isinstance(node, ast.AnnAssign) else node.targets[0].id)
        )
        line = node.lineno
        owner = (
            "engine"
            if name == "self_test"
            else "experiments"
            if name == "main" or 882 <= line < 995
            else "driver"
            if 582 <= line < 825
            else "state"
        )
        owners[name] = owner
        start = min([line] + [d.lineno for d in getattr(node, "decorator_list", [])])
        part = "".join(lines[start - 1 : node.end_lineno])
        if name == "main":
            part = part.replace(
                "def main(argv: list[str] | None = None)", "def cli(argv, run_tests)"
            )
            part = part.replace("if self_test(exhaustive=", "if run_tests(exhaustive=")
        chunks[owner].append(part)
        dependencies[owner].update(n.id for n in ast.walk(node) if isinstance(n, ast.Name))
    owners.pop("main")
    for module, parts in chunks.items():
        head = [*imports]
        for other in ("state", "driver", "experiments"):
            names = sorted(
                n
                for n, o in owners.items()
                if o == other != module and (module == "engine" or n in dependencies[module])
            )
            if names:
                head.append(f"from .{other} import " + ", ".join(names))
        if module == "engine":
            head.append("from .experiments import cli")
            parts.insert(
                -1,
                "def main(argv: list[str] | None = None) -> int:\n    return cli(argv, self_test)",
            )
        path.with_name(module + ".py").write_text(
            "\n".join(head) + "\n\n" + "\n\n".join(parts) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    {"2": detectors, "3": broker, "8": poker}[sys.argv[1]]()
