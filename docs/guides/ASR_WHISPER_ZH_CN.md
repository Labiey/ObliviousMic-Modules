# Whisper 本地语音识别

本地 ASR（org.obliviousmic.asr）使用 Whisper Small，默认 CPU int8。模块接收 16 kHz 单声道音频，输出带源媒体时间戳的 TextSegment。识别在本机完成。

## 安装与连接

在框架使用的 Python 环境准备 speech 依赖，再从模块库安装 Whisper。正式安装包包含四个模型资源，框架校验后导入公共缓存。可直接选用模型，无需登记声音。使用纯代码开发包或需重建模型缓存时，按模块的资源声明准备模型。

    麦克风或音频文件.audio → Whisper.audio
    Whisper.text → 字幕文本输出.text

text 可以分给字幕、翻译或 TTS。输入停止说话、达到分段时限或正常结束时提交待识别语句。

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `language` | `auto` | 自动检测，也可选择中文 `zh`、英文 `en` 或日文 `ja` |
| `max_segment_seconds` | 6 秒 | 每段连续语音的上限 |
| `silence_ms` | 500 ms | 判断一句话结束的停顿时长 |
| `minimum_speech_ms` | 200 ms | 最短有效语音 |
| `silence_dbfs` | -48 dBFS | 静音检测阈值 |

运行时按语句输出最终结果，正常结束会排出剩余语句。更改参数后保存并重新应用处理图。参见[参数声明](../../modules/asr/settings.schema.json)、[模型资源](../../modules/asr/resources.json)和[模块 README](../../modules/asr/README.md)。
