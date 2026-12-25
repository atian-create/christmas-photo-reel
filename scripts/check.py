"""Offline preflight for the two-clip preset. Does not read user media."""
import json
import subprocess
import sys

try:
    from reel import check, ff, ROOT
    from portrait import CASCADE
    import cv2
    import numpy
except ImportError as exc:
    sys.exit(f'缺少依赖，请在同一环境运行 python -m pip install -r requirements.txt\n{exc}')

def main():
    if CASCADE.empty():
        sys.exit('未找到人脸检测数据，请核对 OpenCV 安装。')
    rows = json.loads((ROOT/'assets/timeline.json').read_text(encoding='utf-8'))
    total = check(rows)
    if total != 630 or rows[6]['start'] != 331:
        sys.exit('内置时间表已更改，请核实换景和总帧数。')
    cmd = ff()+['-f','lavfi','-i','color=c=gray:s=64x64:r=30',
                '-frames:v','1','-c:v','libx264','-pix_fmt','yuv420p','-f','null','-']
    subprocess.run(cmd, check=True)
    for name in ('references/prompts.md','references/editing.md','SKILL.md','start.html'):
        if not (ROOT/name).is_file():
            sys.exit(f'缺少 {name}，请完整解压目录。')
    print(f'基础环境通过 · OpenCV {cv2.__version__} · NumPy {numpy.__version__} · H.264')
    print(f'{len(rows)} 张定格 · {total} 帧 · {total/30:g} 秒。未测试可选模型或外部生成服务。')

if __name__=='__main__':
    main()
