# 阿甜的圣诞写真复刻 Skill

**两段视频，12 次快门，一条 21 秒的竖屏写真。** 从一张成年人物照和一条参考视频开始，也可以直接用拍好或生成好的两段短片。

[14 条中文提示词](references/prompts.md) · [三种使用示例](examples/quickstart.md) · [本地剪辑说明](references/editing.md) · [可修改的时间表](assets/timeline.json)

## 第一次用，先做这三步

1. 在仓库上方点 **Code → Download ZIP**。解压后双击 **start.html**。手册能离线打开，按步骤复制提示词。手机上可直接看 [文字版](references/prompts.md)。
2. 把包含 SKILL.md 的整个文件夹交给能读本地文件的 AI。如果要安装成 Skill，把这一层目录命名为 christmas-photo-reel，放到助手的技能目录里。只用聊天也能拿到提示词。
3. 按手里的素材选一句发给 AI。要自动剪片，助手需要能运行本地脚本。

| 手头有 | 从哪条开始 | 会得到什么 |
| --- | --- | --- |
| 一张人物照和喜欢的参考视频 | 01 | 拆镜头、三版选稿、两套服装和背景 |
| 人物与场景都定好了 | 08、09 | 两段可直接提交给视频生成工具的提示词 |
| 已有室内、雪地两条原片 | 10 | 12 张直闪照片、前后对比、时间表和一条 MP4 |
| 只有个别表情糊或太暗 | 14 | 重新选帧，按原节奏修正局部 |

**还没有视频，复制这段**

> 请读取 christmas-photo-reel/SKILL.md，分析我给的参考视频，先给三版供我选。确认后以同一张人物照做室内红裙和雪地亮绿裙，分别给 5 秒、15 秒的动作提示词。等我把两段原片给你再剪辑。

**已经有两条原片，复制这段**

> 用 $christmas-photo-reel 帮我剪这两条视频。红裙 5 秒、绿裙 15 秒，各挑 6 张清晰的原帧。先检查眼神、手指和歪头笑，修复细节，模拟机顶直闪，再按 21 秒模板卡点。请把成片、12 张照片和修前修后对比一起给我。只用我提供的音乐，没提供就导出静音版。

## 如果你想直接运行

准备 Python 3.10–3.12，进入解压后的目录。将两段单人竖屏原片放进 input 文件夹，命名为 red.mp4 和 green.mp4。在独立的 Python 环境中执行以下命令。

~~~sh
python -m pip install -r requirements.txt
python scripts/check.py
python scripts/reel.py --red input/red.mp4 --green input/green.mp4 --out output
~~~

把自己的本地音轨加进去，在最后一行末尾加上 `--audio input/mix.m4a --snap`。没有音轨就保持静音。第二次运行请换一个空输出目录。只想预览 12 张照片时加 `--stills-only --width 540`。

## 实际做了什么

| 阶段 | 处理方式 |
| --- | --- |
| 参考与动态 | 标注镜头、停顿和光线，给出两段动作提示词。示例使用 HappyWan 480P。生图和视频生成需另有可用工具，项目不附带调用额度。 |
| 自动挑帧 | 分动作比较眼部清晰度和运动幅度，歪头时尝试旋转检测。保留有意闭眼的抓拍和备选帧。 |
| 直闪与细节 | 估计人物区域，提亮脸部，压暗背景，保护白绒边。默认是常规图像增强，AI 超分需另备模型权重。 |
| 后期剪辑 | 动态片段取舍、变速，插入定格。约 11.03 秒换景，默认 1080×1920、30 fps、630 帧。自动卡点只在预设快门附近微调。 |

两套造型各 6 张的时间表针对这个案例。更换人物后请看对比图。动作不在预设时间附近时，要相应调整时间表。没有清晰原帧时，锐化不能补回真实细节。

仓库只提供提示词、配置、代码和文档。请自备有权使用的人像、视频与声音。后期脚本在本地运行。模型、第三方工具及素材各有自己的使用条件。

## Christmas Photo Reel

A creator skill and local video workflow for two portrait clips. Start with a reference and a portrait, or edit two vertical clips of 5 and 15 seconds. Review 12 candidate freeze frames, apply a direct-flash look and export a 21-second portrait reel. The editor uses OpenCV and FFmpeg. Neural detail enhancement is optional. Bring your own media and audio.

[MIT License](LICENSE)
