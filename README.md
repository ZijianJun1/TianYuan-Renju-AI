<div align="center">

# 天元 · 国际连珠 AI (`TianYuan Renju AI`)

**旗舰液态玻璃跨端体验（Windows 桌面版 × Android 手机离线版）× AlphaRenju 6.8 双规则独立双大模型（12.6M 国际连珠 Elo 2833 + 12.6M 无禁手纯对称专精大师）+ C++20 `df-pn` VCT 攻防双引擎平台**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Android ARM64 APK](https://img.shields.io/badge/Android-ARM64%20Offline%20APK-3ddc84.svg)](../../releases/latest)
[![Flutter](https://img.shields.io/badge/Mobile-Flutter%20%2B%20NDK%20C%2B%2B20-02569b.svg)](mobile_app/README.md)
[![Python 3.12+](https://img.shields.io/badge/Desktop-Python%203.12%2B%20Qt6-3776ab.svg)](src/qml/MainWindow.qml)
[![C++20 Engine](https://img.shields.io/badge/Engine-C%2B%2B20%20%2B%20df--pn%20VCT-00599c.svg)](src/engine/renju_engine.cpp)
[![DirectML GPU](https://img.shields.io/badge/GPU-DirectML%20FP16%20%2F%20ONNX-ee4c2c.svg)](src/app/gpu_net.py)

</div>

---

## ✨ 界面预览

### 📱 Android 移动旗舰版（完整离线 12.6M · 液态玻璃流体动效）

| 星海 · 深空（人机实战 · Elo 2833） | 晴空 · 樱花（浅色动态飘樱） | AI 斗蛐蛐（双引擎实时对抗） | 液态玻璃球面滑块 & 26 法定开局 |
| :---: | :---: | :---: | :---: |
| <img src="docs/screenshots/mobile_arena_starsea.png" width="210" /> | <img src="docs/screenshots/mobile_arena_sakura.png" width="210" /> | <img src="docs/screenshots/mobile_aivai_clash.png" width="210" /> | <img src="docs/screenshots/mobile_academy_glass.png" width="210" /> |

### 🖥️ Windows 桌面旗舰版

| 欧泊 · 极简苹果（浅色 · 本榧金木） | 晴空樱花（深色 · 胡桃深木 · GPU 飘樱） |
| :---: | :---: |
| ![Opal Light Arena](docs/screenshots/arena_opal_light.png) | ![Sakura Dark Arena](docs/screenshots/arena_sakura_dark.png) |

| 棋谱与复盘库（内置 300 局世界职业名局） | 国际连珠 RIF 禁手实验室 & 26 法定开局图鉴 |
| :---: | :---: |
| ![Pro Classics Library](docs/screenshots/library_pro_classics.png) | ![Academy 26 Openings](docs/screenshots/academy_26_openings.png) |

---

## 🚀 核心特性

### 1. 双规则独立专精超级棋力架构（内置 DirectML 全显卡 GPU 旗舰 + C++20 CPU 兜底）
- **开箱即用零配置全显卡加速（v6.8 全能整合版）**：内置微软 **ONNX Runtime DirectML FP16** 硬件加速内核，无需安装 Python / CUDA / 任何脚本，解压双击即可在 **NVIDIA RTX/GTX、AMD Radeon、Intel 锐炫/核显** 上满血运行 12.6M 旗舰大模型（自动识别双显卡笔记本独显；如检测到本地 `gpu_runtime/` 亦无缝兼容 PyTorch CUDA）。
- **国际连珠专精 · AlphaRenju 6.5 GPU（Elo 2833）**：12.6M 参数 **StarDome-v6 16 通道战术残差网络**（Fixed-B16 Pure-FP16 硬件 Metacommand 批量 MCTS），融合 73M KataGomo 蒸馏知识与 16 万局 RIFDB 世界职业赛事数据，专为 RIF 禁手规则优化。
- **无禁手 / Swap2 专精 · AlphaRenju 6.8 Freestyle Master（全新独立 12.6M 纯对称大模型）**：在 **762 万盘 73M KataGomo 无禁手（`fs15x`）局面 × 8 重对称（约 6,100 万视角）** 上专项蒸馏，采用纯颜色对称（STM）输入输出（黑白镜像数学误差 `0.0000000`），彻底消除连珠模型在无禁手下的黑棋 `-23.6%` 低估偏差与三三/四四漏算；在 80 局均衡无禁手实战对抗中以 **70.6% 胜率（56 胜 1 和 23 负，双杀比 17:1，净涨 +152 Elo）** 碾压旧版。
- **职业九段 · 拟人名局流（Elo 2782）**：基于国际连珠职业大赛棋谱精调，还原世界冠军实用布局与实战飞刀。
- **AlphaRenju 4.5 CPU（双规则蒸馏兜底）**：纯 C++20 编写的 **130K MixNet-dwconv3x3** 引擎，已完成连珠 + 无禁手双规则均衡蒸馏，无 DX12 显卡设备也能秒速深度对弈。
- **精确战术攻防杀棋引擎 & 16,148 条双规则隔离开局书**：内置 C++20 **24 层 VCF + 18 层 `df-pn` VCT 主动追杀**、**根节点对手 VCT 防守护盾 + 战术热点（三三/四四/四三）强制注入**、100% 精准的 **RIF 9.3 递归禁手裁决** 及 **Swap2 精确五连豁免**；8 重对称开局库扩充至 **16,148 条**（6,774 连珠 + 9,374 无禁手，按 Zobrist 规则位严格隔离）。

### 2. macOS Tahoe 级 Liquid Glass 桌面美学与极致丝滑体验
- **四套旗舰主题热切换**：欧泊极简苹果、星海原生（纯 GPU 闪烁星穹）、晴空樱花（纯 GPU 飘落樱花）、素简昼夜；内置 4 种质感棋盘（本榧金木 / 胡桃深木 / 青瓷玉石 / 欧泊石墨）。
- **零延迟纯 GPU 棋盘交互**：棋盘底图与悬停虚影、禁手透视红线、AI 热力主变推演彻底分离，鼠标在 225 格间高速扫过仅耗时 **2.43 ms（0 次 Canvas 重绘）**，背景动画丝滑不掉帧。
- **极速异步冷启动**：GPU 引擎采用后台异步预热，主窗口首帧约 **1.3 秒**弹出，无阻塞等待。
- **原生桌面细节**：无边框窗口自动兼容 Windows 自动隐藏任务栏弹出、Spotlight 快捷指令面板（`Ctrl+K`）、顶部弹性灵动岛、窄屏自适应右侧浮层抽屉、物理建模木石落子声学混音器。

### 3. 完整国际大赛规则与专业复盘工具链
- **四大规则协议**：RIF 国际连珠标准、RIF 世锦赛经典（26 开局 + 三手交换 + 五手两打）、Swap2 国际五子棋锦标赛、自由无禁手五子棋。
- **交互式复盘与分支试下**：全盘 AI 雷达逐手点评（妙手 / 稳健 / 缓手 / 失误 / 败着）、可点击胜率走势曲线、悬停热力点预览后续 4~8 手主变虚影、随时切入任意历史步试下变化分支。
- **多模式与棋谱生态**：支持玩家 vs AI、双人同屏、AI 斗蛐蛐 26 开局自动巡回赛；支持 SGF / 坐标文本导入导出、1280×1480 高清木盘海报导出，内置 SQLite 棋谱库与 **300 局世界职业名局**。

---

## 📊 棋力与性能实测

| 评测项目 | 实测结果 |
| :--- | :--- |
| **AlphaRenju 6.8 无禁手专精 12.6M vs 旧版连珠 12.6M**（40 组均衡无禁手局面黑白互换 80 局，同等耗时） | **56 胜 1 和 23 负（胜率 `70.6%`，95% 置信下界 `63.7%`，`LLR = +6.15`）**，双杀比 **`17 : 1`**，纯模型净涨 **`+152 Elo`** |
| **未见过 73M 无禁手验证集（`fs15x/data2510.npz`，4,096 局面）** | **Top-1: `62.40%`**（+3.05%）· **Top-3: `87.92%`** · **WDL CE: `0.5330`**（旧 `1.1049`，误差降 2.07×）· **严重误判 Flip: `1.54%`**（旧 `11.74%`，降 7.6×）· **黑棋偏差: `-0.41%`**（旧 `-23.64%`） |
| **AlphaRenju 6.5 国际连珠 GPU vs 73M 蒸馏初代 CPU 基线**（10 种 RIF 开局黑白互换 20 局，同等 260ms/步，关闭开局书） | **20 胜 0 和 0 负（100.0% 完胜）**，执黑 10/10、执白 10/10（含花月/雨月/云月执白翻盘） |
| **内置 DirectML FP16 vs PyTorch CUDA BF16 实测**（RTX 5070 Ti，12.6M StarDome-v6，64 局面） | **Top-1 与 FP32 一致率 `100.0%`（64/64）**，WDL 最大误差 `0.00298`；端到端 `B=16` 耗时 **`3.57 ms`（`4,480 局面/秒`）**，对比 PyTorch BF16（`7.51 ms`）**提速 2.1×** 且运行库体积缩小 **180×** |
| **未见过 73M KataGomo 教师验证集一致率**（`data100.npz`，4,096 局面） | **Top-1: 63.38%** · **Top-3: 88.43%** · WDL 交叉熵 `0.5204`（对比 CPU 基线 `40.87% / 65.09% / 0.7371`） |
| **棋盘 225 格高速扫过延迟** | **`2.43 ms`**（`0.011 ms/格`），Canvas 重绘 **`0` 次** |
| **全能单包冷启动 & GPU 就绪**（Windows 11 + RTX 5070 Ti，零外部依赖） | 主窗口秒开，DirectML 12.6M GPU + 6,774 开局库后台异步就绪仅 **`1.15 s`（源码） / `~4.2 s`（独立 EXE）** |

---

## 🛠️ 快速开始

### 📱 Android 手机版：单包 APK 下载即装（100% 离线 · 零广告）
1. 前往本仓库右侧 **[Releases](../../releases/latest)** 页面，下载安卓正式安装包：
   - **`TianYuan-Renju-Android-v1.1-arm64.apk`**（约 `104 MB`，ARM64 签名正式包，支持覆盖 v1.0 无损升级）
2. 手机直接安装即可离线畅玩，完整内置：
   - ✅ **双规则独立 12.6M 旗舰大模型**：国际连珠 **AlphaRenju 6.5（Elo 2833）** + 无禁手专精 **AlphaRenju 6.8 Freestyle Master（+152 Elo）**，按规则单会话懒加载热切换，零额外内存开销
   - ✅ **16,148 条双规则隔离 8 重开局书** + **C++20 NDK 24 层 VCF / 18 层 `df-pn` VCT 主动追杀与对手防守护盾**
   - ✅ **自研 GLSL 液态玻璃滑块**：球面光学折射、几何原生果冻弹簧与橡皮筋边缘越界回弹、深浅色丝滑渐变过渡、Edge-to-Edge 全面屏零白边适配
   - ✅ **双人对弈 / 人机对弈（6 档棋力与执黑执白直选）/ AI 斗蛐蛐观战** + 防误触二次确认落子
   - ✅ **300 局世界职业名局库**、**RIF 9.3 禁手透视实验室** 与 **26 法定开局图鉴**

### 🖥️ Windows 桌面版：一键解压即玩全能版（零配置）
1. 前往本仓库右侧 **[Releases](../../releases/latest)** 页面，下载：
   - **`TianYuan-Renju-v6.8-Win64-AllInOne.zip`**（约 `276 MB`）
2. 解压到任意文件夹，直接双击 **`天元国际连珠AI.exe`** 即可畅玩！
3. **内置全部内容，无需任何额外安装**：
   - ✅ 完整 macOS 液态玻璃前端 + 4 套旗舰主题 + 物理木石音效
   - ✅ 完整 **三套 12.6M DirectML FP16 大模型**：国际连珠旗舰（Elo 2833）+ 无禁手专精大师（+152 Elo）+ 职业九段拟人流（Elo 2782）+ **16,148 条双规则开局库**
   - ✅ 内置 **DirectML 硬件加速引擎**（NVIDIA / AMD / Intel 显卡均自动满血加速，无显卡电脑自动切至双规则蒸馏 C++20 CPU 引擎）
   - ✅ 内置 **300 局世界职业锦标赛名局** 与 **RIF 26 法定开局图鉴**

> 不再需要安装 Python、不再需要下载第二个权重包、不再需要运行 PowerShell 命令！

### 方式二：从源码运行（开发者）

**环境要求**：Python 3.12+、C++20 编译器（Windows 推荐 [w64devkit](https://github.com/skeeto/w64devkit) 或 MSYS2 MinGW-w64 `g++ >= 12`）。

```powershell
# 1. 克隆仓库
git clone https://github.com/ZijianJun1/TianYuan-Renju-AI.git
cd TianYuan-Renju-AI

# 2. 安装基础依赖（PySide6 / Pillow / NumPy）
pip install -r requirements.txt

# 3. 编译 C++20 高性能连珠核心引擎 DLL
powershell -ExecutionPolicy Bypass -File src\engine\build_engine.ps1

# 4. 启动应用
python src\main.py
```

### 方式三：自行打包 Windows 独立 EXE
```powershell
pip install pyinstaller
powershell -ExecutionPolicy Bypass -File src\scripts\build_all.ps1
```

### 运行自动化验证套件
```powershell
# C++20 禁手规则、VCF/VCT 战术杀棋黄金测试
python src\tests\test_engine_golden.py

# 全量 UI、音效、动态钟控与性能回归测试
python src\tests\test_full_verification.py
```

---

## 📁 项目结构

```text
TianYuan-Renju-AI/
├── src/
│   ├── main.py                      # Qt6 / PySide6 桌面入口（单实例锁 + 异步预热）
│   ├── TianYuanRenju.spec           # PyInstaller 独立离线打包配置
│   ├── app/
│   │   ├── controller.py            # 核心游戏状态机、动态钟控、AI 调度与复盘控制器
│   │   ├── engine_bridge.py         # C++20 renju_engine.dll ctypes 零拷贝桥接
│   │   ├── gpu_net.py               # 12.6M StarDome-v6 16通道神经网络与 BF16 推理
│   │   ├── gpu_mcts.py              # 批量 GPU PUCT MCTS + C++ df-pn VCT 混合搜索
│   │   ├── storage.py               # SQLite 棋谱库、SGF 解析与高清木盘海报导出
│   │   ├── audio_fx.py              # WinMM 多声道物理木石音效混音器
│   │   ├── window_shell.py          # Windows 无边框窗口壳层 & 自动隐藏任务栏弹出修复
│   │   └── apple_fonts.py           # 跨平台自适应字体加载器
│   ├── engine/
│   │   ├── renju_engine.cpp         # C++20 核心引擎（MixNet + PVS + VCF + df-pn VCT）
│   │   ├── renju_rules.inl          # RIF 9.3 递归禁手裁决（三三/四四/长连/假活三）
│   │   └── build_engine.ps1         # 一键编译脚本
│   ├── qml/
│   │   ├── MainWindow.qml           # Opal 2.5 Tahoe 主窗口、顶栏灵动岛与快捷键
│   │   ├── ArenaPage.qml            # 对弈舞台 & 响应式停靠/浮层右侧面板
│   │   ├── LibraryPage.qml          # 棋谱与 300 世界职业名局库
│   │   ├── AcademyPage.qml          # 禁手实验室 & RIF 26 法定开局图鉴
│   │   ├── PreferencesPage.qml      # 全页偏好设置与 4 套主题画廊
│   │   └── opal/                    # Liquid Glass Shader、纯 GPU 棋盘与 macOS 风格控件库
│   ├── scripts/                     # 打包脚本、GPU 运行时安装、蒸馏与职业融合训练脚本
│   └── tests/                       # 规则黄金测试与 UI 全量回归验证
├── models/                          # 内置轻量 CPU 引擎与 300 名局（GPU 权重从 Release 下载）
├── mobile_app/                      # Flutter + C++20 NDK + ONNX Mobile 安卓移动旗舰版
│   ├── android/app/src/main/cpp/    # C++20 NDK 原生引擎与 JNI 桥接
│   ├── assets/shaders/              # GLSL 液态玻璃球面折射着色器 (droplet_lens.frag)
│   ├── lib/                         # 四套主题、液态玻璃流体物理、对弈/棋谱/开局/设置四端页面
│   └── preview_server.py            # 电脑端 440×910 手机实时预览服务（直连本地 AI 引擎）
├── docs/screenshots/                # 桌面版 & 安卓版界面展示图
├── requirements.txt
├── LICENSE                          # MIT License
└── NOTICE.md                        # 第三方协议与开源数据集致谢
```

---

## 🙏 致谢与开源协议

- 本项目基于 **[MIT License](LICENSE)** 开源。
- 第三方依赖（PySide6/Qt6 LGPL-v3、ONNX Runtime / DirectML MIT、PyTorch、Pillow）与训练数据来源（ModelScope / KataGomo 73M 连珠蒸馏语料、RIFDB 国际连珠公开棋谱数据库）详细声明请参阅 **[NOTICE.md](NOTICE.md)**。
- 本仓库不包含任何商业/操作系统专有字体，开箱自动适配当前系统原生无衬线字体。
