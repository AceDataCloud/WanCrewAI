"""Wan input contracts and native CrewAI generation and query tools."""

from __future__ import annotations

import json
from typing import Any, Literal

from crewai.tools.tool_failure import ToolFailure
from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, model_validator

from ._base import RetrieveTaskInput, ServiceTool, https_urls


class StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


WanModel = Literal[
    "wan3.0-video", "wan2.6-t2v", "wan2.6-i2v", "wan2.6-i2v-flash", "wan2.6-r2v"
]


class WanMedia(StrictInput):
    type: Literal[
        "first_frame",
        "last_frame",
        "reference_image",
        "reference_video",
        "reference_audio",
        "file",
        "link",
    ]
    url: AnyHttpUrl


class WanInput(StrictInput):
    prompt: str = Field(min_length=1, description="Describe the video to generate.")
    model: WanModel = "wan2.6-t2v"
    duration: int = Field(
        default=5,
        strict=True,
        ge=-1,
        le=30,
        description="Seconds: 5, 10, or 15 for Wan 2.6; 2–30 or -1 (smart duration) for Wan 3.",
    )
    resolution: Literal["480P", "720P", "1080P"] | None = None
    ratio: Literal["adaptive", "16:9", "4:3", "1:1", "3:4", "9:16"] | None = Field(
        default=None, description="Wan 3 video aspect ratio."
    )
    audio: bool | None = Field(default=None, description="Whether to generate audio.")
    image_url: AnyHttpUrl | None = Field(
        default=None, description="Wan 2.6 image-to-video frame."
    )
    reference_video_urls: list[AnyHttpUrl] | None = Field(
        default=None, min_length=1, description="Wan 2.6 reference-to-video inputs."
    )
    media: list[WanMedia] | None = Field(
        default=None,
        min_length=1,
        max_length=10,
        description="Wan 3 ordered frame URLs or a set of reference URL inputs.",
    )

    @model_validator(mode="after")
    def validate_model_parameters(self):
        if self.model == "wan3.0-video":
            if self.image_url or self.reference_video_urls:
                raise ValueError("Wan 3 accepts reference inputs through media")
            if self.duration != -1 and self.duration < 2:
                raise ValueError("Wan 3 duration must be 2–30 seconds or -1")
            if self.media:
                frame_types = {"first_frame", "last_frame"}
                supplied = [item.type for item in self.media]
                frames = frame_types.intersection(supplied)
                if frames and (frames != set(supplied) or len(frames) != len(supplied)):
                    raise ValueError(
                        "Choose one entry per frame and use frames without references"
                    )
                if "last_frame" in frames and "first_frame" not in frames:
                    raise ValueError("A last frame requires a first frame")
            return self

        if self.media or self.ratio:
            raise ValueError("media and ratio require Wan 3")
        if self.duration not in {5, 10, 15}:
            raise ValueError("Wan 2.6 duration must be 5, 10, or 15 seconds")
        if self.model == "wan2.6-t2v" and (self.image_url or self.reference_video_urls):
            raise ValueError(
                "Wan 2.6 text-to-video accepts a prompt without visual references"
            )
        if self.model == "wan2.6-r2v" and (
            self.image_url or not self.reference_video_urls
        ):
            raise ValueError("Wan 2.6 reference-to-video requires reference video URLs")
        if self.model in {"wan2.6-i2v", "wan2.6-i2v-flash"} and (
            not self.image_url or self.reference_video_urls
        ):
            raise ValueError("Wan 2.6 image-to-video requires one first frame URL")
        return self


def _generation_payload(args: dict[str, Any]) -> dict[str, Any]:
    payload = {**args, "async": True}
    if args["model"] != "wan3.0-video":
        payload["action"] = (
            "text2video" if args["model"] == "wan2.6-t2v" else "image2video"
        )
    return payload


class _WanTool(ServiceTool):
    service = "Wan"
    task_path = "/wan/tasks"

    def _media_urls(self, result: dict[str, Any]) -> list[str]:
        data = result.get("data")
        items = (
            [item for item in data if isinstance(item, dict)]
            if isinstance(data, list)
            else [result]
        )
        return https_urls([item.get("video_url") for item in items])


class WanGenerateVideoTool(_WanTool):
    name: str = "Wan by Ace Data Cloud - Generate Video"
    description: str = (
        "Submit one billable Wan generation. Save the task_id and pass it to the retrieval tool. "
        "Inspect usage history before resubmitting an uncertain request."
    )
    args_schema: type[BaseModel] = WanInput
    max_usage_count: int | None = 1

    def _run(self, **parameters: Any) -> str | ToolFailure:
        args = WanInput.model_validate(parameters).model_dump(
            mode="json", exclude_none=True
        )
        body = self._request("/wan/videos", _generation_payload(args))
        result = self._normalize(body, "", retrieved=False)
        return result if isinstance(result, ToolFailure) else json.dumps(result)


class WanRetrieveTaskTool(_WanTool):
    name: str = "Wan by Ace Data Cloud - Retrieve Task"
    description: str = "Read an existing Wan task by its original ID, optionally waiting up to 240 seconds."
    args_schema: type[BaseModel] = RetrieveTaskInput

    def _run(self, task_id: str, wait_seconds: int = 0) -> str | ToolFailure:
        return self._retrieve(task_id, wait_seconds)
