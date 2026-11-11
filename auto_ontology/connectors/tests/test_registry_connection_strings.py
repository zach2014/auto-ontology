# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

from auto_ontology.connectors.registry import parse_connection_strings


def test_parse_connection_strings_accepts_commas_and_newlines() -> None:
    raw = """
        postgresql://localhost/first
        clickhouse://localhost/second,

        snowflake://account?database=third
    """

    assert parse_connection_strings(raw) == [
        "postgresql://localhost/first",
        "clickhouse://localhost/second",
        "snowflake://account?database=third",
    ]


# ---------------------------------------------------------------------------
# Table filters on env-configured connections
# ---------------------------------------------------------------------------
#
# A connection stored by the UI carries a dict, so it can express a table
# filter. CONNECTION_STRINGS used to carry no dict at all, so an
# env-configured warehouse was ingested whole: for a multi-tenant source that
# meant tens of thousands of relations and millions of columns, an OOM kill
# mid-parse, and a restart loop. The URL's query params close that gap.


class _FakeConnector:
    """Stands in for a real driver: records the string, connects to nothing."""

    dialect = "mysql"

    def __init__(self, connection_string: str) -> None:
        self.connection_string = connection_string
        self.database_name = "uni"

    def close(self) -> None:
        pass


def _env_connectors(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> list[_FakeConnector]:
    """Load connectors from CONNECTION_STRINGS with the cache and catalog bypassed."""
    import auto_ontology.connectors.registry as registry

    monkeypatch.setattr(
        "auto_ontology.dal.connections.list_connections", lambda: []
    )
    monkeypatch.setitem(registry.CONNECTOR_REGISTRY, "mysql", _FakeConnector)
    monkeypatch.setenv("CONNECTION_STRINGS", raw)
    registry._connectors = None
    return registry.get_connectors()


def test_env_connection_string_expresses_a_table_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connectors = _env_connectors(
        monkeypatch, "mysql://u:p@host:3306/uni?table_allow_regex=%5Edwd_"
    )

    [connector] = connectors
    table_filter = connector.table_filter
    assert table_filter.active
    assert table_filter.keep("dwd_bd_b_ec_creative_compose")
    assert not table_filter.keep("user_12345_orders")


def test_env_connection_string_expresses_a_deny_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connectors = _env_connectors(
        monkeypatch, "mysql://u:p@host:3306/uni?table_deny_regex=%5Euser_"
    )

    [connector] = connectors
    assert connector.table_filter.keep("dwd_jzt_orders")
    assert not connector.table_filter.keep("user_1_x")


def test_an_invalid_env_filter_is_dropped_not_fatal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connectors = _env_connectors(
        monkeypatch, "mysql://u:p@host:3306/uni?table_allow_regex=%5Bunclosed"
    )

    [connector] = connectors
    table_filter = getattr(connector, "table_filter", None)
    assert table_filter is None or not table_filter.active


def test_an_env_connection_without_params_has_no_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connectors = _env_connectors(monkeypatch, "mysql://u:p@host:3306/uni")

    [connector] = connectors
    assert not getattr(connector, "table_filter", None) or not (
        connector.table_filter.active
    )
