# 在 CrewAI 中使用 Wan

在源码目录运行 `python -m pip install .`。从 [Ace Data Cloud 应用控制台](https://platform.acedata.cloud/console/applications) 复制应用 API Key 后，设置 `ACEDATACLOUD_API_KEY`。如果密钥限制 API，请允许 `/wan/videos` 和 `/wan/tasks`。

将 `WanRetrieveTaskTool()` 提供给 Agent，即可查询任务。获得生成授权后，可加入 `WanGenerateVideoTool()`。每次生成返回一个供后续查询的 `task_id`。若仍在处理中，请继续查询原任务 ID。

Wan 3 支持文本、首尾帧或带类型的参考素材。Wan 2.6 可按模型使用纯文本、首帧图片或参考视频。

[安装和完整示例](../README.md) · [API 指南](https://docs.acedata.cloud/en/guides/wan/wan_videos)
