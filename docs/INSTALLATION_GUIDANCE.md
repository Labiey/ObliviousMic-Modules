# 模块安装声明

模块可在 `obliviousmic.module.json` 中声明：

```json
"installation": {"direct": false}
```

`true` 表示作者声明在本体基础环境中无需额外准备即可安装使用；
`false` 表示需要按 README 安装依赖、准备模型或配置服务。缺失表示未声明。
此字段不包含安装命令，框架不会自动执行 README 或模块提供的环境安装指令。
支持的本体版本沿用 `framework.min` / `framework.max_exclusive`。

WebUI 圆圈勾号要求 `direct` 为 true 且本体版本在声明范围内；其他情况
显示三角形感叹号。本体版本范围仅提示；现有 API、系统架构、依赖、
完整性及运行检查仍保留。安装依赖后应手动重启后端再安装模块。
标识不会根据本机模型、依赖或服务状态变化，不表示安全审核通过。

本轮在 `catalog/index.json` 的每个官方模块条目旁补充 `installation`。
它按模块 ID、版本及 ZIP 摘要关联，不修改已发布 ZIP 或 external/internal
declaration 的一致性规则。本轮没有重打包或替换已有 Release。
框架随附目录同步保存这些说明；后续新包可直接在声明中提供此字段。

当前八个官方扩展模块均声明 `direct: false`：

| 模块 | 需要准备的内容 |
| --- | --- |
| CAM++ | 推理依赖和一次声音登记 |
| BSRNN | 推理／烧录依赖、合法可用模板与声音初始化 |
| ASR Whisper | Whisper 推理依赖及本地模型资源 |
| DPDFNet | 推理依赖和模型资源 |
| 在线语音合成 | 服务商凭据、音色等配置 |
| 文本翻译 | 所选引擎依赖，部分接口需凭据和服务配置 |
| 在线语音识别 | 所选服务商的凭据和配置 |
| 悬浮字幕 | Windows 和可用的 Python/Tk 图形运行环境 |

是否已经在某台机器上准备完成，不改变上述作者声明。
官方模块的 GitHub 图标统一指向本仓库，各模块细节见 `modules/` 对应 README。
