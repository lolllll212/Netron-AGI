"""Cross-partition V3 footprint locks and serialized fallback verdicts."""

from __future__ import annotations

from early_agi.verify import Footprint, verify_disjoint_footprints


def test_disjoint_partitions_allow_shared_read_only_inputs() -> None:
    left = Footprint(reads=frozenset({"shared", "a"}), writes=frozenset({"a"}))
    right = Footprint(reads=frozenset({"shared", "b"}), writes=frozenset({"b"}))
    verdict = verify_disjoint_footprints((left, right))
    assert verdict.status == "DISJOINT"
    assert verdict.disjoint
    assert not verdict.serialized
    assert verdict.conflicts == ()


def test_read_write_and_write_write_conflicts_are_coupled() -> None:
    left = Footprint(writes=frozenset({"x"}))
    right = Footprint(reads=frozenset({"x"}))
    verdict = verify_disjoint_footprints((left, right))
    assert verdict.status == "COUPLED"
    assert verdict.serialized
    assert any("read_write:x" in conflict for conflict in verdict.conflicts)

    both = verify_disjoint_footprints((left, Footprint(writes=frozenset({"x"}))))
    assert both.status == "COUPLED"
    assert any("write_write:x" in conflict for conflict in both.conflicts)


def test_boundary_symbols_are_read_only_not_writable() -> None:
    left = Footprint(reads=frozenset({"interface"}), writes=frozenset({"a"}))
    right = Footprint(reads=frozenset({"interface"}), writes=frozenset({"b"}))
    assert verify_disjoint_footprints((left, right), boundary_symbols={"interface"}).disjoint
    writer = Footprint(writes=frozenset({"interface"}))
    verdict = verify_disjoint_footprints((writer, right), boundary_symbols={"interface"})
    assert verdict.status == "COUPLED"
    assert any("boundary_write:interface" in conflict for conflict in verdict.conflicts)


def test_unknown_escaped_global_and_effectful_partitions_downgrade() -> None:
    pure = Footprint(reads=frozenset({"input"}))
    for partition in (
        Footprint(unknown_calls=frozenset({"external.call"})),
        {"escaped_mutables": {"items"}},
        {"global_writes": {"STATE"}},
        Footprint(effects=frozenset({"proc.spawn"})),
    ):
        assert verify_disjoint_footprints((partition, pure)).status == "COUPLED"


def test_cross_module_pure_helpers_do_not_force_coupling() -> None:
    helpers = {
        "billing/ledger.py": "def subtotal(items):\n    return sum(item['price'] for item in items)\n",
        "billing/tax.py": "def tax(amount, rate):\n    return amount * rate\n",
    }
    pipeline = {
        "billing/pipeline.py": (
            "from .ledger import subtotal\n"
            "from .tax import tax\n\n"
            "def charge(items, rate=10):\n"
            "    base = subtotal(items)\n"
            "    return base + tax(base, rate)\n"
        )
    }
    verdict = verify_disjoint_footprints(({"sources": helpers}, {"sources": pipeline}))
    assert verdict.status == "DISJOINT"
    assert verdict.unknown == ()


def test_global_write_and_unanalyzed_call_in_sources_are_coupled() -> None:
    writer = {"state.py": ("VALUE = 0\n\ndef set_value():\n    global VALUE\n    VALUE = 1\n")}
    reader = {"reader.py": "from state import VALUE\n\ndef read():\n    return VALUE\n"}
    verdict = verify_disjoint_footprints(({"sources": writer}, {"sources": reader}))
    assert verdict.status == "COUPLED"
    assert any("VALUE" in conflict for conflict in verdict.conflicts)

    unknown = {"mod.py": "def mutate(items):\n    items.append(1)\n"}
    assert verify_disjoint_footprints(({"sources": unknown}, {"sources": reader})).status == "COUPLED"
