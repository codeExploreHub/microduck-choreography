# MicroDuck Choreography

让 MicroDuck 在同一次 MuJoCo 仿真里随《欢乐颂》完成 32 秒的双足舞蹈。乐谱按 120 BPM 编排，四个乐句依次是摇首屈膝、扭身回望、低位双弹与定格、摆腿和鞠躬。程序在本地从音符合成立体声伴奏。

舞步由节拍时钟、关节目标和姿态反馈共同驱动。训练先搜索每个乐句的动作参数，练习换步时继承上一乐句的物理状态，再训练谢幕及曲终的平衡。完整评估从站立姿态开始，中途没有重置。

## 从哪里读代码

| 文件 | 内容 |
|---|---|
| [ode/suite.py](ode/suite.py) | `Suite.score_commands` 编排四个乐句，`reward` 计算候选策略得分，`train_phrases`、`train_cadence`、`balance_finish` 完成三阶段种群搜索 |
| [ode/beat_dance.py](ode/beat_dance.py) 和 [ode/march.py](ode/march.py) | 早期的踏拍、屈膝和交替抬腿训练，为四乐句提供基础控制参数 |
| [ode/music.py](ode/music.py) | 16 小节音符、和声、打击乐与立体声合成 |
| [ode/performance.py](ode/performance.py) | 录制一次连续仿真，叠加乐句、拍位并合成有声 MP4 |
| [presets](presets) | 本机训练得到的三版参考策略和训练初值 |

## 运行

使用 Python 3.12 和 Linux。本项目在 Windows 的 WSL2 Ubuntu 中验证。以下命令在本仓库根目录的 Bash 中执行。CPU 可完成这套参数搜索，录制使用 EGL。Ubuntu 的系统依赖可用 `sudo apt install git python3-venv libegl1 libgl1-mesa-dri fonts-dejavu-core` 安装；安装 `fonts-noto-cjk` 或使用 WSL 可读取的微软雅黑字体可显示中文动作提示。

```bash
git clone --branch dance-steps --single-branch https://github.com/pollen-robotics/microduck_rl.git deps/microduck_rl
git -C deps/microduck_rl checkout --detach bdb798961031424ce0c30abaa3f19d843831a0af
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py evaluate
python run.py render
```

成片位于 `runs/ode-to-joy-suite/Ode-to-Joy-Suite.mp4`。如已有指定版本的上游仓库，可用 `export MICRODUCK_RL_DIR=/path/to/microduck_rl` 指向它。已有训练环境也可以直接使用其 Python。

## 训练自己的版本

修改 `ode/suite.py` 里的乐句动作、时间或者奖励目标后，给新实验一个单独的输出目录。

```bash
python run.py --output-dir runs/experiment-01 train
python run.py --output-dir runs/experiment-01 evaluate
python run.py --output-dir runs/experiment-01 render
```

`train` 依次运行乐句训练、谢幕训练和收势平衡训练。它使用随附的基础控制策略，并把新策略写到实验目录中的 `ode-to-joy-suite/policy.json`。评估与录制优先读取同一实验目录的策略，空目录使用 `presets/` 的参考策略。再次在同一实验目录训练会更新该实验的文件。

## 从单人舞蹈视频训练

用原视频中的左右脚高度差、屈膝、侧倾和肩部朝向生成 50 Hz 的参考轨迹。脚被遮住时的短缺口通过插值补齐，片尾缺失沿用最后一个可见姿势。手臂摆动映射到头颈，人体转圈映射为有限幅度的扭身。单机位测量适合全身和双脚清楚可见的片段。

先在单独的视觉环境安装 `mediapipe==0.10.32`、`opencv-contrib-python` 和 `scipy`，下载 [Google Pose Landmarker Full 模型](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task)。在本仓库根目录执行第一条命令。其余命令使用前文的仿真环境，并将 `MICRODUCK_RL_DIR` 指向上游仓库。Windows 和 WSL 可以通过同一个目录共享轨迹文件。

```bash
python ode/video_reference.py dance.mp4 pose_landmarker_full.task runs/my-dance/reference.npz
python ode/video_imitation.py runs/my-dance/reference.npz runs/my-dance --generations 22
python ode/video_imitation.py runs/my-dance/reference.npz runs/my-dance --refine-events
python ode/video_imitation.py runs/my-dance/reference.npz runs/my-dance --refine-turn
python ode/video_imitation.py runs/my-dance/reference.npz runs/my-dance --refine-legs
python ode/video_compare.py dance.mp4 runs/my-dance/reference.npz runs/my-dance
```

输出包括训练参数 `policy.json`、五组独立仿真的 `evaluation.json` 和保留原声的并排视频 `comparison.mp4`。默认从种子 901 起选取第一个完整跳完的评估种子，也可用 `--seed` 指定。评估对每只脚分别计数，实测离地峰值达到 8 mm、与同侧参考峰相差不超过 160 ms 计为匹配。视频只在所选种子连续完成整段仿真时导出。

### 加入连续换重和迈步转身

需要当前版本 `video_reference.py` 提取的新轨迹，其中含有舞者的步宽、髋部相对双脚的横移、手腕高度和开合。下例沿用已训练的基础舞步，另存增强版。Pollen Robotics 的步态网络在转身阶段接收角速度和头姿指令，舞蹈训练拟合的是进退场时机、角速度反馈和全身动作参数。左右膝和髋在相邻抬脚之间持续跟踪原片。评估报告同时给出相同时间窗口内的原舞与仿真转角。

```bash
mkdir -p runs/expressive
curl -fL https://huggingface.co/pollen-robotics/microduck-policies/resolve/236d1835b03ac7b45d962efbf2fe3a6940206112/alpha_walking.onnx -o runs/expressive/walking.onnx
python ode/video_reference.py dance.mp4 pose_landmarker_full.task runs/expressive/reference.npz
for stage in turn style opening timing landing; do
  python ode/video_expression.py runs/expressive/reference.npz runs/my-dance/policy.json runs/expressive/walking.onnx runs/expressive --stage "$stage"
done
python ode/video_compare.py dance.mp4 runs/expressive/reference.npz runs/expressive
```

### 跟踪脚尖内扣、外开和提跟

使用同一原片和上一步的舞步策略。视觉环境从左右脚的脚跟和前脚掌关键点估计鞋的朝向，并以骨盆为基准扣除整个人转身的部分。MuJoCo 每 20 ms 直接从左右脚底姿态量取鞋尖朝向和鞋底倾角。训练同时比较逐帧角度、两脚开合幅度、同侧抬脚时差和稳定性。人体目标按照机器人的活动范围缩放。单机位看不清脚尖的时刻会从角度评分中排除。

```bash
python ode/video_reference.py dance.mp4 pose_landmarker_full.task runs/footwork/reference.npz
for stage in swivel steps detail balance articulation turn_clock entry; do
  python ode/video_footwork.py runs/footwork/reference.npz runs/expressive runs/footwork --stage "$stage"
done
python ode/video_compare.py dance.mp4 runs/footwork/reference.npz runs/footwork --seed 901
python ode/video_footwork_closeup.py dance.mp4 runs/footwork/reference.npz runs/expressive runs/footwork --start 3.2 --end 12.0 --seed 901
```

按顺序执行七个阶段。它们依次学习两脚转向、每一拍的起落、短促扭动、快步后的平衡、中段的扭脚幅度、转身中的换脚时机，以及进转身时单脚离地的高度和早晚。训练通过多组仿真搜索髋膝踝控制参数，转身沿用前一阶段的步态网络。旧版参考文件缺少鞋尖和脚跟通道，需要用当前的提取脚本重新生成。

完整原声视频是 `comparison.mp4`。脚部特写 `footwork-closeup.mp4` 把原舞、上一版、新版按相同时间并排。换视频时可用 `--crop X Y W H` 指定舞者脚部在画面中的区域，四个值均为相对原片宽高的比例。整段逐步时差见 `step-timing.csv`。角度误差和开合幅度见 `footwork-comparison.json`，其中开合幅度取两脚夹角的第 95 百分位减第 5 百分位。抬起、落下时刻估自各脚的高度曲线，单机位原片只提供接触时刻的近似值。

## 参考结果与来源

随附参数在本机的 8 组独立初始条件下都完成了 32 秒，7 组在曲终后继续站稳 1.5 秒。种子 901 的录制为 25 fps、800 帧。这些数值对应随附策略和固定版本的仿真环境。各次重新训练的结果可用相同指标比较。[八组评估](examples/evaluation.json) · [种子 901 的录制指标](examples/recording.json)

另一次实验把这份源代码放到独立目录，使用空的实验输出目录，从随附的基础参数运行完整的 `python run.py train`。本次训练包含 65 轮乐句搜索、25 轮谢幕搜索和 14 轮收势平衡搜索。新权重在同样的 8 组初始条件下均跳完整曲，并在曲终后继续站稳 1.5 秒。[重新训练的权重和训练记录](examples/retrained/policy.json) · [重新训练后的八组评估](examples/retrained/evaluation.json)

让 MicroDuck 随音乐跳舞的想法受到电磁波 Studio 的 DuckEMW 演示启发。本项目的《欢乐颂》乐句设计、种群搜索、动作测量和配乐在本项目中借助 Codex 开发。机器人几何、MuJoCo 场景和 BAM 加载接口来自 Pollen Robotics，舵机动力学来自 Rhoban BAM。[DuckEMW](https://github.com/emwstudio/DuckEMW) · [依赖与署名](THIRD_PARTY.md)

本项目的训练代码、配乐合成代码和随附策略参数采用 **Apache-2.0**。外部依赖和机器人网格按各自上游条款使用。[本项目许可证](LICENSE) · [Pollen Robotics 的模型许可](https://github.com/pollen-robotics/microduck_rl/blob/bdb798961031424ce0c30abaa3f19d843831a0af/LICENSE-MODELS.md)
