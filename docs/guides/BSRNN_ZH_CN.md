# BSRNN 目标说话人分离

BSRNN（`org.obliviousmic.bsrnn`）从混合语音中提取目标说话人的声音。模块输入 `mixture`、输出 `separated`，处理格式为 16 kHz 单声道，其他音频格式由框架协商转换。

    麦克风.audio → BSRNN.mixture → BSRNN.separated → 音频设备输出.audio

## 模板和声音准备

1. 安装 BSRNN 正式包，并在框架环境准备 models 依赖。默认后端为 ONNX Runtime CPU、单线程，OpenVINO 按需另装。
2. 在「模块设置」选择或新建参数表，在初始化区域导入有权使用、且与当前实现相符的模板 ONNX。
3. 提供至少 4 秒合适的目标用户语音（WAV 或 FLAC），执行「初始化声音」。软件会复用参数表关联的声纹，或先登记声音，再选取合适的语音片段并烧录分离模型。
4. 在图中选择这套参数表，验证应用并启动会话。

正式安装包含初始化用的公共声纹模型。分离模板由用户导入，烧录结果保存在本机档案。四秒是最低时长，初始化还会检查身份与片段质量。

## 参数与接线

- 使用模型匹配的窗口与步长，默认 `win=512`、`hop=128`。流式推理为每个实例保留循环状态，按源音频时间标记输出，输入结束时排空重建的音频尾部。
- 如需身份门控，另将麦克风接入 [CAM++](CAMPLUS_ZH_CN.md)，把 CAM++.decision 接到 Gate.control，把 BSRNN.separated 接到 Gate.audio。BSRNN 可以独立完成初始化和音频处理。
- 如果实时处理跟不上，先观察节点服务耗时、队列和设备欠载，再在自己的线路中比较推理后端、CPU 线程数和系统电源模式。

参见[参数声明](../../modules/bsrnn/settings.schema.json)、[模块 README](../../modules/bsrnn/README.md)和[许可说明](../../modules/bsrnn/licensing.md)。
