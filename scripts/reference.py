"""Build silent contact sheets and estimate freeze spans on a local portrait reference."""
import argparse
import csv
from pathlib import Path
import subprocess as sp
import cv2 as cv
import numpy as np
from reel import ff,local,save,label

def analyze(video,out,seconds,threshold):
    out = Path(out)
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):
        raise ValueError('请选择空目录')
    cmd = ff()+['-i',local(video),'-an','-map','0:v:0','-t',str(seconds),'-vf',
                'fps=30,scale=144:256:force_original_aspect_ratio=decrease,pad=144:256:(ow-iw)/2:(oh-ih)/2',
                '-pix_fmt','bgr24','-f','rawvideo','pipe:1']
    frames = np.frombuffer(sp.check_output(cmd),'uint8').reshape((-1,256,144,3))
    if len(frames)<2:
        raise ValueError('视频过短或无画面')
    gray = [cv.cvtColor(a,cv.COLOR_BGR2GRAY)[26:219,12:132] for a in frames]
    delta = [999.] + [float(cv.absdiff(b,a).mean()) for a,b in zip(gray,gray[1:])]
    windows,start = [],None
    for n,d in enumerate(delta+[999.]):
        if d<=threshold:
            if start is None:
                start = n-1
        elif start is not None:
            if n-start>=8 and 18<gray[start].mean()<245:
                if (windows and start-windows[-1][1]<=2 and
                        cv.absdiff(gray[windows[-1][1]-1],gray[start]).mean()<9):
                    windows[-1] = (windows[-1][0],n)
                else:
                    windows.append((start,n))
            start = None
    with (out/'holds.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['start_30','end_exclusive_30','start_s','end_s','hold_s','mean_luma'])
        for a,b in windows:
            writer.writerow([a,b,round(a/30,3),round(b/30,3),round((b-a)/30,3),round(gray[a].mean(),1)])
    for stem,idx in [('overview',list(range(0,len(frames),15))),
                     ('holds',[(a+b-1)//2 for a,b in windows])]:
        for j in range(0,len(idx),24):
            cards = [label(frames[i],f'{i/30:.2f}s') for i in idx[j:j+24]]
            while len(cards)%6:
                cards.append(np.zeros_like(frames[0]))
            save(out/f'{stem}-{j//24+1:02d}.jpg',
                 np.vstack([np.hstack(cards[n:n+6]) for n in range(0,len(cards),6)]))
    print(f'已看 {len(frames)/30:.2f} 秒画面，找到 {len(windows)} 段疑似定格，请对照图复核。')

if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video')
    p.add_argument('--seconds',type=float,default=25)
    p.add_argument('--threshold',type=float,default=1.2)
    p.add_argument('--out',required=True)
    a = p.parse_args()
    if not 0<a.seconds<=120:
        p.error('请选 0 到 120 秒内的短片区间')
    analyze(a.video,a.out,a.seconds,a.threshold)
