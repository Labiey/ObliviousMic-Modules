# TTS — 云端语音合成

模块 ID `org.obliviousmic.tts`，版本 1.5.1，Apache-2.0。

```text
文本输入／ASR／翻译 → TTS → 音频设备输出
                       → 字幕（原文 text 输出）
```

## 配置

实时音频工作台的快捷控件随供应商显示对应的音色。「全部 N 项」可切换供应商，
并调整所选供应商适用的其他实时参数。见 [实时音频工作台](../../docs/module-format.md#live-audio-workbench)。

1.4.0 支持实时调参及参数表切换。图运行时，在节点参数中选择已保存的参数表，点击「保存并更新实时参数」；语言、供应商、音色、Azure 语速／音调、密钥、端点、模型和请求超时均可实时更新。当前合成请求仍使用原设置完成，下一个尚未执行的请求使用新设置；已排队播放的音频保留，音频时间轴、去重记录和请求统计不会清空。切换参数表的节点引用也会保存，重启仍使用所选表。

`maximum_audio_seconds` 决定图的播放缓冲预算，仍需停止设备、验证并应用。若新表改变了该值，会拒绝实时切换并保留当前图。配置校验失败不会使运行图退出；更新设置本身不发送计费请求。

默认选择百炼。填写所选服务的密钥后，保存设置、验证并应用图。

| 后端 | 最简配置 |
| --- | --- |
| 阿里云百炼（qwen） | API Key、匹配的北京／新加坡地域；默认模型和音色可直接使用 |
| Azure Speech | Speech Key、区域；可选语言、音色、语速与音调 |
| DeepSeek TTS（deepseek） | DeepSeek API Key；默认海星（`stella`），可选暗潮（`tide`） |

### DeepSeek TTS

在 `provider` 选择 **DeepSeek TTS**，填写 `DeepSeek API Key`，选择音色。DeepSeek 根据文本自动识别语种。`Filter Markdown` 默认开启，朗读前会去除 Markdown 格式。密钥、音色和此开关均可实时更新。

模块通过 HTTP `POST /v1/tools/tts` 提交每段最终文本，以 24 kHz、16 位单声道 PCM 接收音频。每句接收完成后进入播放队列。网络异常或确认的响应中断会跳过该句，后续新消息仍可合成。使用 DeepSeek 无需安装额外依赖。[DeepSeek 语音合成指南](https://api-docs.deepseek.com/zh-cn/guides/tts/)

### 百炼模型接口

按模型名称自动选择协议，无需手选 HTTP／WebSocket：

- `qwen3-tts-flash` 等原有模型使用 HTTP，默认音色 `Cherry`。
- `qwen-audio-3.1-tts-flash`／`qwen-audio-3.1-tts-plus` 及 Qwen-Audio 3.0 TTS 使用 WebSocket 任务接口。
  音色留空时 3.1 使用 `longanhuan_v3.1`，3.0 使用 `longanhuan`。
  已填写的系统／复刻音色原样使用，不自动替换。不同模型的音色不可混用。
- 高级参数 `qwen_workspace_id` 可选，用于业务空间专属域名；留空使用对应地域的标准域名。
- WebSocket 接收 24 kHz、16-bit 单声道 PCM，在内存中校验完整任务后交给现有语句播放队列。
  限制总时长、音频字节数、事件数与单次响应大小；中途失败不播放不完整语音，也不自动重试。
- 依赖 `websockets>=15,<17`（BSD-3-Clause），由 Python 依赖安装，不把库代码捆绑进模块 ZIP。

协议依据：[接入流程](https://help.aliyun.com/zh/model-studio/qwen-audio-tts-websocket-api)、
[客户端事件](https://help.aliyun.com/zh/model-studio/qwen-audio-tts-client-events)、
[服务端事件](https://help.aliyun.com/zh/model-studio/qwen-audio-tts-server-events)、
[音色列表](https://help.aliyun.com/zh/model-studio/qwen-audio-tts-voice-list)。客户端为独立实现，未复制示例代码。

百炼和 Azure 的语言支持自动判断／中文／英文／日文。Azure 语速和音调均为倍率，默认 1，范围 0.5～2。
输出为 24 kHz 单声道 PCM，框架按后续端口转换格式；text 输出成功合成的最终原文。
不需要模型、声音档案或参考音频。1.2.0 已移除本地合成后端和自动启动服务的实现。
升级时如原参数表使用已移除的后端，请重新选择云端后端并配置密钥，
不会自动把原来的本地语音任务切换为付费云调用。

只有最终且非空的文本段会请求服务；同一段不重复合成。网络请求运行在独立进程，
准备和健康检查不发送测试请求。超时／停止可结束工作进程，不自动重试或切换供应商。
密钥通过有界 IPC 传递，不放在命令行。生成音频在内存中传递，不写入仓库。

1.3.1 将已识别的服务请求错误限制在当前语句：网络超时、HTTP 限流／拒绝、
无效服务响应时不输出本句音频或字幕，保留进程和处理图，后续新消息可以继续合成。
相同消息 ID 不会被轮询无限重发；需要重发时重新提交一条消息。
主页监控显示失败原因和次数，下一次成功后清除当前错误提示。
默认不自动重试付费合成请求，避免超时后重复计费；不自动换模型、音色或供应商。
启动参数错误、IPC 故障、模块程序异常和音频契约错误仍按框架故障处理。
需要本次同步更新的 ObliviousMic 源码，包含 `sdk.RequestStatus` 和请求状态监控支持。

## 来源与许可证

原始 Apache-2.0 客户端代码，包含 LICENSE 和 NOTICE，不捆绑模型、供应商 SDK 或密钥。
所选云服务、音色和生成内容的使用另受供应商条款约束。
协议测试覆盖百炼、Azure 和 DeepSeek、Azure SSML／语速音调、音频校验、错误脱敏、文本去重和音频时钟。
