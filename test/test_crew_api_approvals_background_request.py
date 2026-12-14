"""``background_request`` on the Owner approval read: the dashboard's own approval row.

A pending approval that a background job raised carries, as ``background_request``,
that request as ``GET /api/approvals`` lists it, so the dashboard can read its
approval list from ``GET /v1/crew/owner/approvals``. Every other approval carries
``null``. The shadow comparison below reads both routes on one gateway state and
fails on any difference.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from test_crew_api_approvals import (
    AS_OWNER,
    LIST,
    _background,
    _cancel,
    _decision,
    _identity,
    _listed,
    _native,
    _state,
    _valid,
)

from kiro_crew.dashboard import crew_api_approvals as approvals
from kiro_crew.dashboard import handlers
from kiro_crew.dashboard.routes import crew_api
from kiro_crew.testing.wait import async_wait_until


@pytest.fixture(autouse=True)
def _hermetic_home(tmp_path, _floor_monkeypatch):
    _floor_monkeypatch.setenv("KIROCREW_HOME", str(tmp_path))


def _serve_both(state: Any) -> TestClient:
    """The Crew API routes and the dashboard's own approval list, over one *state*."""
    app = web.Application(middlewares=[_identity])
    app["state"] = state
    crew_api.register(app)
    app.router.add_get("/api/approvals", handlers.api_approvals)
    return TestClient(TestServer(app))


async def _dashboard_list(client: TestClient) -> list[dict[str, Any]]:
    response = await client.get("/api/approvals", headers=AS_OWNER)
    body = await response.json()
    assert response.status == 200, body
    return body


async def _shadow_compare(client: TestClient) -> list[dict[str, Any]]:
    """Both reads of the pending background approvals; fails on any difference."""
    owner_rows = await _listed(client, limit="100")
    from_owner = [row["background_request"] for row in owner_rows if row["background_request"]]
    dashboard = await _dashboard_list(client)
    assert from_owner == dashboard
    return owner_rows


async def _task_gate(state: Any, request_id: str) -> asyncio.Task:
    """A task runner gate with every optional field the record can carry."""
    task = asyncio.get_running_loop().create_task(
        state.request_approval(
            request_id,
            "taskrunner",
            "aws",
            tool_input="s3 ls " + "x" * 3000,
            tool_purpose="list the bucket",
            slot="run-slot",
            run_task_id="run-1",
            task_index=2,
            person_only=True,
            aws_first_use="first",
            soft_confirm="row-7",
            soft_confirm_why="why",
        )
    )
    await async_wait_until(
        lambda: request_id in state._pending_approvals,
        describe=lambda: f"approval {request_id!r} never registered",
    )
    return task


@pytest.mark.asyncio
async def test_the_owner_read_carries_the_dashboards_rows_and_nothing_else(tmp_path, monkeypatch):
    state = _state(tmp_path, monkeypatch)
    async with _serve_both(state) as client:
        cron = await _background(state, "cron-1", slot="cron-slot")
        gate = await _task_gate(state, "task-gate-1")
        prompt = _native(state, "native-1")
        rows = await _shadow_compare(client)
        by_request = {row["tool"]: row for row in rows}
        # A chat turn's own prompt is no background request.
        assert by_request["shell"]["background_request"] is None
        gated = state._pending_approvals["task-gate-1"]
        served = next(
            row["background_request"]
            for row in rows
            if row["background_request"] and row["background_request"]["id"] == "task-gate-1"
        )
        assert served == gated
        # The full input, where ``arguments.input`` is cut short.
        assert len(served["tool_input"]) > approvals.ARGUMENTS_MAX
        assert set(served) == set(approvals.BACKGROUND_REQUEST_FIELDS)
        for row in rows:
            _valid("OwnerApproval", row)
        prompt.cancel()
        await _cancel(cron, gate)


@pytest.mark.asyncio
async def test_an_answered_or_replaced_request_is_no_longer_carried(tmp_path, monkeypatch):
    state = _state(tmp_path, monkeypatch)
    async with _serve_both(state) as client:
        first = await _background(state, "cron-1")
        (row,) = await _shadow_compare(client)
        assert (
            row["background_request"]["instance"] == state._pending_approvals["cron-1"]["instance"]
        )

        answered = await client.post(
            _decision(row["id"]), json={"decision": "allow"}, headers=AS_OWNER
        )
        body = await answered.json()
        assert answered.status == 200, body
        assert body["background_request"] is None
        await asyncio.wait_for(first, timeout=10)

        # A new request under the same caller id is a new approval; the old one names
        # no request any more.
        second = await _background(state, "cron-1")
        read = await client.get(f"{LIST}/{row['id']}", headers=AS_OWNER)
        assert (await read.json())["background_request"] is None
        rows = await _shadow_compare(client)
        assert [r["background_request"]["instance"] for r in rows] == [
            state._pending_approvals["cron-1"]["instance"]
        ]
        await _cancel(second)


@pytest.mark.asyncio
async def test_a_second_read_with_nothing_new_writes_nothing(tmp_path, monkeypatch):
    """The dashboard polls this list: only a read that gives a new id writes the record."""
    from kiro_crew.dashboard import crew_api_approval_records as record_file

    saves: list[int] = []
    real_save = record_file.save

    def counted_save(*args: Any, **kwargs: Any) -> Any:
        saves.append(1)
        return real_save(*args, **kwargs)

    monkeypatch.setattr(record_file, "save", counted_save)
    state = _state(tmp_path, monkeypatch)
    async with _serve_both(state) as client:
        task = await _background(state, "cron-1")
        await _shadow_compare(client)
        first = len(saves)
        assert first == 1, "the first read gives the request its id and writes it once"
        await _shadow_compare(client)
        await _shadow_compare(client)
        assert len(saves) == first
        await _cancel(task)


@pytest.mark.asyncio
async def test_no_background_request_is_shown_with_nothing_waiting(tmp_path, monkeypatch):
    state = _state(tmp_path, monkeypatch)
    async with _serve_both(state) as client:
        assert await _shadow_compare(client) == []
