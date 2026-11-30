# Wan by Ace Data Cloud for CrewAI

<img src="https://raw.githubusercontent.com/AceDataCloud/WanDify/df6a5a0b7fc575f2c5305bda394686b66e6c8ca1/_assets/icon.png" width="64" height="64" alt="Wan" />

Use native CrewAI tools to submit one Wan video generation and query its original task ID. [简体中文](https://github.com/AceDataCloud/WanCrewAI/blob/main/readme/README_zh_Hans.md)

## Install

From the source checkout, install with `python -m pip install .`. When the first PyPI release is available, install `crewai-wan==0.1.0`.

Copy the raw application API key from the [Applications console](https://platform.acedata.cloud/console/applications) and set `ACEDATACLOUD_API_KEY`. For a restricted key, allow `/wan/videos` and `/wan/tasks`.

## Submit and retrieve the same task

Give an agent `WanRetrieveTaskTool()` to query tasks. Add `WanGenerateVideoTool()` after authorizing a generation. Running the following example submits one billable generation.

```python
import json

from wan_crewai import WanGenerateVideoTool, WanRetrieveTaskTool

generate = WanGenerateVideoTool()
retrieve = WanRetrieveTaskTool()
submission = generate.run(
    prompt="A paper boat drifting down a quiet river",
    model="wan3.0-video",
    duration=5,
)
if not isinstance(submission, str):
    raise RuntimeError(submission.message)
task_id = json.loads(submission)["task_id"]
result = retrieve.run(task_id=task_id)
print(result)
```

When a result is pending, query the same `task_id` later. A successful terminal result returns its HTTPS media URLs. A timeout can leave the outcome unknown. Check usage history before any new submission.

Wan 3 accepts text, typed frame URLs or a set of reference media URLs. Wan 2.6 has separate text, first-image, and reference-video models.

[Public API guide](https://docs.acedata.cloud/en/guides/wan/wan_videos) · [Usage history](https://platform.acedata.cloud/console/usages) · [Artwork source](https://github.com/AceDataCloud/WanDify/blob/df6a5a0b7fc575f2c5305bda394686b66e6c8ca1/_assets/icon.png)
