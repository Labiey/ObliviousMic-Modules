# Subtitles 悬浮字幕模块

Subtitles（org.obliviousmic.subtitles）接收并透传 TextSegment，可在置顶窗口显示 ASR、翻译或文字输入的结果。运行需要 Windows 和可用的 Python/Tk。

    ASR.text → Subtitles.text → 字幕文本输出.text

在「模块设置」保存参数表，将其分配给 Subtitles 节点，验证并应用图后启动会话。拖动窗口上方可以移动位置。

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `enabled` | `true` | 开启字幕窗口 |
| `font_size` / `opacity` | 28 / 0.88 | 字号和不透明度 |
| `display_seconds` | 8 秒 | 字幕显示时长 |
| `position` | `bottom` | 窗口初始位置，亦可选 `top` |
| `click_through` | `false` | 让鼠标事件穿过窗口 |
| `overlay_hotkey` | 空 | 录制显示和隐藏窗口的全局快捷键 |
| `show_in_offline` | `false` | 是否在离线任务中开启字幕窗口 |

未设置快捷键时，收到文字才创建窗口。关闭窗口后，本次会话保持关闭。配置快捷键时，窗口随会话启动，快捷键和关闭按钮可隐藏窗口，按快捷键再次显示。隐藏期间继续接收字幕。为文字输入、字幕与音效选择不同快捷键，停止会话会释放快捷键。

窗口用于显示当前字幕。需保留可导出的文本时，将输出接到字幕文本输出端点。详见[参数声明](../../modules/subtitles/settings.schema.json)和[模块 README](../../modules/subtitles/README.md)。
