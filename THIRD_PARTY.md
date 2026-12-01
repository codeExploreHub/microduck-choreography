# 来源与署名

| 来源 | 本项目如何使用 |
|---|---|
| 电磁波 Studio 的 [DuckEMW](https://github.com/emwstudio/DuckEMW) | 音乐驱动机器鸭的演示启发了本项目。此发布目录中的舞谱、训练器、参数和实验记录来自本项目的《欢乐颂》实验。运行时依赖见下列条目。 |
| Pollen Robotics 的 [microduck_rl](https://github.com/pollen-robotics/microduck_rl/tree/bdb798961031424ce0c30abaa3f19d843831a0af) | 用户单独获取固定提交。运行时从该仓库加载 MuJoCo 场景、机器鸭几何，以及 [infer_policy.py](https://github.com/pollen-robotics/microduck_rl/blob/bdb798961031424ce0c30abaa3f19d843831a0af/scripts/infer_policy.py) 中的 `load_bam_model` 和 `load_mujoco_with_bam`。 |
| Rhoban 的 [Better Actuator Models](https://github.com/Rhoban/bam/tree/62bd8ce12154340be97e06f7f41a0ca8f116d967) | XL330 舵机的电压、力矩和摩擦模型。Python 安装清单固定到上述 Git 提交。 |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | 物理步进、接触测量和离屏渲染。数值计算、编码和图像工具见 [requirements.txt](requirements.txt)。 |
| 路德维希·范·贝多芬《欢乐颂》主题 | `ode/music.py` 将主题写为音符序列，在本地合成此版本的伴奏与音轨。 |
| Google [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) | 可选的视频模仿流程在本地推断单人姿态，模型由使用者从 Google 单独取得。对照视频左侧画面和原声来自使用者提供的输入文件。 |
| Pollen Robotics 的 [microduck-policies](https://huggingface.co/pollen-robotics/microduck-policies/tree/236d1835b03ac7b45d962efbf2fe3a6940206112) | 增强版在转身阶段使用官方预训练的 `alpha_walking.onnx`。本地搜索学习转入、转出、速度和姿态等舞蹈控制参数；步态网络保持冻结。复现时按固定版本下载，训练和回放通过 SHA-256 核对文件。 |

Pollen Robotics 的固定版本将源代码与 MJCF 文件列为 Apache-2.0，将其列出的机器人和试验台 STL 网格列为 **CC BY-NC-SA 4.0**，著作权人为 **Pollen Robotics**。上游仓库由使用者单独检出。本项目的 Apache-2.0 授权适用于本项目自己的发布内容。分享上游网格或其修改版时，署名、非商业使用和相同方式共享等条件以模型许可证为准。[上游软件许可](https://github.com/pollen-robotics/microduck_rl/blob/bdb798961031424ce0c30abaa3f19d843831a0af/LICENSE) · [上游模型许可](https://github.com/pollen-robotics/microduck_rl/blob/bdb798961031424ce0c30abaa3f19d843831a0af/LICENSE-MODELS.md) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
