"""Exercise the wire contract and same-task boundaries with a controlled HTTP transport."""

import json
from unittest.mock import patch

import httpx
import pytest
from crewai.tools.tool_failure import ToolFailure
from pydantic import ValidationError

from wan_crewai import WanGenerateVideoTool, WanRetrieveTaskTool
from wan_crewai._base import ServiceHTTPError


def response(payload, status=200):
    return httpx.Response(status, json=payload)


@pytest.mark.parametrize(
    "input_args, expected",
    [
        (
            {
                "model": "wan3.0-video",
                "duration": 8,
                "ratio": "9:16",
                "media": [
                    {"type": "first_frame", "url": "https://example.org/first.png"},
                    {"type": "last_frame", "url": "https://example.org/last.png"},
                ],
            },
            {
                "model": "wan3.0-video",
                "duration": 8,
                "ratio": "9:16",
                "media": [
                    {"type": "first_frame", "url": "https://example.org/first.png"},
                    {"type": "last_frame", "url": "https://example.org/last.png"},
                ],
            },
        ),
        ({}, {"model": "wan2.6-t2v", "duration": 5, "action": "text2video"}),
        (
            {"model": "wan2.6-i2v", "image_url": "https://example.org/first.png"},
            {
                "model": "wan2.6-i2v",
                "image_url": "https://example.org/first.png",
                "duration": 5,
                "action": "image2video",
            },
        ),
        (
            {
                "model": "wan2.6-r2v",
                "reference_video_urls": ["https://example.org/reference.mp4"],
            },
            {
                "model": "wan2.6-r2v",
                "reference_video_urls": ["https://example.org/reference.mp4"],
                "duration": 5,
                "action": "image2video",
            },
        ),
    ],
)
def test_generation_submits_exactly_once(input_args, expected):
    tool = WanGenerateVideoTool(api_key="fixture-secret")
    with patch(
        "httpx.Client.post", return_value=response({"task_id": "same-id"})
    ) as post:
        result = json.loads(tool.run(prompt="Quiet sunrise", **input_args))
    post.assert_called_once()
    assert post.call_args.args[0] == "https://api.acedata.cloud/wan/videos"
    assert post.call_args.kwargs["json"] == {
        "prompt": "Quiet sunrise",
        "async": True,
        **expected,
    }
    assert result["task_id"] == "same-id" and result["status"] == "pending"
    assert "fixture-secret" not in str(tool.model_dump())
    assert "api_key" not in tool.args_schema.model_fields


@pytest.mark.parametrize(
    "invalid",
    [
        {"model": "wan2.6-i2v"},
        {"model": "wan3.0-video", "duration": 1},
        {
            "model": "wan3.0-video",
            "media": [{"type": "last_frame", "url": "https://example.org/last.png"}],
        },
        {
            "model": "wan3.0-video",
            "media": [
                {"type": "first_frame", "url": "https://example.org/first.png"},
                {"type": "reference_video", "url": "https://example.org/reference.mp4"},
            ],
        },
    ],
)
def test_invalid_arguments_fail_before_submission(invalid):
    tool = WanGenerateVideoTool(api_key="fixture-secret")
    with patch("httpx.Client.post") as post, pytest.raises(ValueError) as error:
        tool.run(prompt="quiet sunrise", **invalid)
    assert isinstance(error.value.__cause__ or error.value, ValidationError)
    post.assert_not_called()


def test_pending_and_terminal_queries_use_the_same_task():
    tool = WanRetrieveTaskTool(api_key="fixture-secret")
    service_result = {
        "success": True,
        "state": "completed",
        "video_url": "https://example.org/reference.mp4",
    }
    pending = {"id": "same-id", "response": service_result}
    completed = {**pending, "finished_at": 10.1}
    with patch(
        "httpx.Client.post", side_effect=[response(pending), response(completed)]
    ) as post:
        first = json.loads(tool.run(task_id="same-id"))
        second = json.loads(tool.run(task_id="same-id"))
    assert first["status"] == "pending" and first["media_urls"] == []
    assert second["status"] == "succeeded" and second["media_urls"] == [
        "https://example.org/reference.mp4"
    ]
    assert [call.args[0] for call in post.call_args_list] == [
        "https://api.acedata.cloud/wan/tasks"
    ] * 2
    assert [call.kwargs["json"] for call in post.call_args_list] == [
        {"action": "retrieve", "id": "same-id"}
    ] * 2


def test_failure_and_rate_limit_are_distinct():
    retrieve = WanRetrieveTaskTool(api_key="fixture-secret")
    failed = {"id": "same-id", "finished_at": 1, "response": {"success": False}}
    with patch("httpx.Client.post", return_value=response(failed)) as post:
        failure = retrieve.run(task_id="same-id")
    assert isinstance(failure, ToolFailure)
    assert failure.retryable is False
    post.assert_called_once()
    with (
        patch(
            "httpx.Client.post", return_value=response({"error": "limited"}, 429)
        ) as post,
        pytest.raises(ServiceHTTPError) as error,
    ):
        retrieve.run(task_id="same-id")
    assert error.value.status_code == 429
    post.assert_called_once()
