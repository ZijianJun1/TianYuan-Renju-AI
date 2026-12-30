# 天元 · 国际连珠 AI（Android 移动版）

基于 **Flutter + C++20 NDK (`librenju_engine.so`) + ONNX Runtime Mobile (`libonnxruntime.so`)** 构建的离线旗舰连珠 / 五子棋移动端。

## 核心特性
- **完整离线 12.6M 旗舰神经网络**：内嵌 FP16 量化 `StarDome-v6`（Elo 2833）+ 6,774 条 8 重对称职业验真开局库 + C++20 24 层 VCF / 18 层 `df-pn` VCT 战术搜索与 RIF 9.3 递归禁手裁决。
- **液态玻璃光学与流体物理**：自研 GLSL 球面折射着色器（`assets/shaders/droplet_lens.frag`）、双质点几何原生果冻弹簧与双曲橡皮筋边缘越界回弹。
- **四大旗舰主题与沉浸全面屏**：欧泊·极简、星海·深空（实时闪烁星穹）、晴空·樱花（实时飘落花瓣）、素简·暮夜，原生 Android Edge-to-Edge 零白边适配。
- **丰富对局与复盘生态**：双人对弈 / 人机对弈（6 档棋力与棋风）/ AI 斗蛐蛐观战、防误触二次确认落子、300 局世界职业名局、RIF 9.3 禁手实验室与 26 种法定国际连珠开局图鉴。

## 自行编译 Android Release APK
1. 安装 Flutter SDK（3.29+）、Android SDK（API 35）与 Android NDK 27+。
2. 从项目 **[GitHub Releases](../../releases)** 获取模型文件 `alpharenju_v6_mobile.onnx` 与开局库放入 `android/app/src/main/assets/models/`。
3. 运行验证与打包：
```bash
flutter analyze
flutter test
flutter build apk --release --target-platform android-arm64
```

## 电脑端实时手机预览
在已执行 `flutter build web --release --no-web-resources-cdn` 后，直接运行：
```bash
python preview_server.py
```
即可在桌面弹出 `440×910` 独立手机预览窗，并自动直连本地 AI 后端引擎与木石落子音效。
