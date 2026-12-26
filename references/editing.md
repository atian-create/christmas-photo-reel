# 本地后期操作

这里供能在本地运行命令的助手使用。所有命令从含 SKILL.md 的目录执行。示例文件名可换成用户的实际绝对路径，路径有空格时加引号。输出目录需为空，重剪换一个目录。不要覆盖原视频。

## 准备

使用 Python 3.10–3.12。建议新建虚拟环境。示例中的 python 指该环境解释器，macOS 或 Linux 可用 python3 创建环境，Windows 可用 py -3.12。基础依赖为 NumPy、OpenCV 和提供 FFmpeg 的 imageio-ffmpeg。已有 ffmpeg 时优先使用系统版本，需支持 libx264。安装依赖可能需要联网，素材的分析和渲染均在本地。

先建立独立环境。

    python -m venv .venv

在 macOS 或 Linux 运行 `source .venv/bin/activate`，Windows PowerShell 运行 `.venv\Scripts\Activate.ps1`。激活后安装依赖并检查。

    python -m pip install -r requirements.txt
    python scripts/check.py

如果不激活，也可把下文的 python 换成对应环境里的解释器路径。

## A　核对参考片

    python scripts/reference.py reference.mp4 --seconds 25 --out check

只解码指定区间的画面。overview 系列图每 0.5 秒一格，holds 系列图和 holds.csv 记录疑似定格。用原片核实快门闪光、静态摆姿和真正插入的照片，别把静止字幕当成照片。--threshold 默认 1.2，压缩噪声大时可以适当调高。仅用内置模板时可跳过。

## B　看小样并挑片

    python scripts/reel.py --red red.mp4 --green green.mp4 --stills-only --width 540 --out proof

红裙与绿裙各是一条无预制闪白和停顿的单人竖屏视频。默认时长分别 5 秒和 15 秒，容差 1 秒。长片先按用户选定的动作段裁出。脚本统一工作帧率到 24 fps，按中心裁到竖屏，处理宽度为 480 或 720，原始材料请另存。

每个快门点围绕模板的目标原帧，室内前后最多找 5 帧，户外最多找 10 帧，遇到相邻动作会收窄。比较眼部边缘、面部位移和曝光，必要时旋转检测歪头。结果为清晰候选，表情好坏仍需看图。标记 face_found=0 时使用了估计区域，要人工核验。

- contact.jpg 看动作与构图。compare.jpg 按原帧、直闪两列成对显示放大的人脸。
- candidates/09.jpg 里的 09 是镜头号，后一个数字是 24 fps 下的源帧号。绿色条为本次选择。候选图里也有不宜使用的瞬间。
- original 保存选定的工作分辨率原帧。photos 保存已做亮度调整与高清增强的单张 PNG。timing.csv 记录实际使用的源帧与成片时刻。timing.json 保存已使用的剪辑节奏模板。要完全锁定某个选帧请用 CSV 中的 source_pick_24 值加 --pick。
- 比较脸部和发丝，检查背景的灯点、雪花和玻璃反光。原片全糊时换动作区间或补生成，锐化不能还原缺失细节。

## C　默认成片与自动卡点

    python scripts/reel.py --red red.mp4 --green green.mp4 --out final

默认 1080×1920、30 fps、H.264。示例只出静音视频。要配乐时使用已获授权的本地文件。给的是带声音的视频时只取第一条音轨。请把目标音乐段落的起点对齐到 0 秒。可提前把已有快门声和音乐混成一条本地音轨。脚本不会下载音乐或自动补快门声。

    python scripts/reel.py --red red.mp4 --green green.mp4 --audio mix.m4a --snap --out music

--snap 在模板每个快门附近寻找音频瞬态，最多移动 3 个成片帧，保留镜头边界与总长。只对节奏接近的音乐有效。已精确对齐的音轨省去 --snap。短音轨尾部留静音，长音轨截到片尾。若节奏完全不同，先复制 assets/timeline.json，根据实际重拍改各行的 start、shutter、still、end，用 --plan my-timeline.json 指定。不要修改安装包原件。

## D　机顶直闪与可选 AI 超分

默认采用前景估计、局部亮度曲线、背景压暗、细节锐化及高质量缩放。--flash 默认 1，肤色过亮可降到 0.8，最高 1.3。默认不运行神经网络超分，不应称为原生高清。一般先用默认模式验证构图。

若已有可信的 RealESRGAN_x4plus.pth 原版参数文件和受支持的 PyTorch 2.6 以上环境，可加入 --weights 指向本地模型。脚本仅增强选中照片的面部区域，提取高频细节后柔和混回原片。没有权重时不要伪称已完成 AI 修复。CPU 速度可能较慢。可选环境可单独安装 torch，权重不随包提供。

    python scripts/reel.py --red red.mp4 --green green.mp4 --weights models/RealESRGAN_x4plus.pth --out hd

可另建 Python 3.11 或 3.12 环境安装 numpy==1.26.4、opencv-contrib-python==4.11.0.86、mediapipe==0.10.21 和 imageio-ffmpeg，再加 --segment 使用人像分割。该环境只装一种 OpenCV。无图形加速或不支持此版本时去掉 --segment。超分、分割可单独启用。此分享版把双造型案例泛化到其他人物，构图、选帧和过渡会随素材变化。

## E　只换一张

    python scripts/reel.py --red red.mp4 --green green.mp4 --pick 9=151 --pick 12=353 --out revised

示例帧号仅对应示范动作。用自己的候选帧编号替换，也可重复 --pick。帧超出窗口时按实际动作调整时间表副本。若第三方精修了单张，将处理完成的 1080×1920 照片按两位编号放到 fixed 目录，例如 fixed/09.png，执行下一条。精修图直接插入，避免重复闪光。注意同一批次保留原来的 --audio、--weights 等设置。用已微调过的 timing.json 重剪时不要重复 --snap。

    python scripts/reel.py --red red.mp4 --green green.mp4 --plan final/timing.json --retouch fixed --out revised-photo

## F　时间表与验收

脚本适用于六加六的双造型结构。source_start 与 source_pick 是 24 fps 原片基准帧，从零开始。其余时间为 30 fps 成片帧，左闭右开。每行从 start 开始动态，shutter 进入转场，still 开始完全清晰的照片，end 为下一段开头。转场不计在照片停留中。其他段数请按参考单独规划。

| 镜头 | 建议动作 | 快门秒 | 定格秒 | 停留秒 | 转场 |
|---|---|---:|---:|---:|---|
| 01 | 指尖碰唇 | 0.93 | 1.10 | 0.60 | 机械快门 |
| 02 | 贴脸回望 | 2.70 | 2.87 | 0.60 | 机械快门 |
| 03 | 托腮 | 4.53 | 4.73 | 0.73 | 机械快门 |
| 04 | 摊手 | 6.47 | 6.70 | 0.57 | 机械快门 |
| 05 | 扶耳眨眼 | 8.33 | 8.50 | 0.67 | 机械快门 |
| 06 | 收手忍笑 | 10.03 | 10.23 | 0.80 | 机械快门 |
| 07 | 雪中点唇 | 11.97 | 12.03 | 0.67 | 短闪 |
| 08 | 掌心贴颊 | 13.40 | 13.53 | 0.63 | 翻页 |
| 09 | 翻腕摊手 | 14.90 | 15.10 | 0.67 | 右扫 |
| 10 | 换手摊掌 | 16.63 | 16.87 | 0.60 | 左扫 |
| 11 | 拢发闭眼笑 | 18.50 | 18.73 | 0.60 | 机械快门 |
| 12 | 歪头笑收尾 | 19.93 | 20.13 | 0.87 | 黑白回彩 |

导出后重新解码核对总帧数，另检查 12 个停顿的起止、人脸、肤色、音画同步和片尾。若用户只要图片，保留 --stills-only 即可。
