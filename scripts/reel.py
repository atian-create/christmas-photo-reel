"""Christmas portraits. Input movies stay local. Only --audio supplies an audio track."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess as sp
from contextlib import ExitStack
import cv2 as cv
import numpy as np
from portrait import live, choose, crop, print_photo, u8

ROOT = Path(__file__).resolve().parents[1]
FPS = 30
SIZES = {'red':120, 'green':360}


def binary():
    if shutil.which('ffmpeg'):
        return shutil.which('ffmpeg')
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def local(path):
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise ValueError(f'找不到本地文件 {p.name}')
    return str(p)


def ff():
    return [binary(),'-nostdin','-hide_banner','-loglevel','error','-xerror']


def source(path, nominal):
    # Normalize to the edit's time base. Keep 480p vertical detail or up to 720p.
    with_capture = cv.VideoCapture(local(path))
    w = int(with_capture.get(cv.CAP_PROP_FRAME_WIDTH))
    h = int(with_capture.get(cv.CAP_PROP_FRAME_HEIGHT))
    with_capture.release()
    if not (0 < w < h):
        raise ValueError('需要单人竖屏原片。请先确认方向并裁成 9:16。')
    if w/h < .43 or w/h > .72:
        raise ValueError('画面过宽或过窄，请先确认主体位置并裁成 9:16')
    if w/h < .54 or w/h > .59:
        print('提示：按中心裁成 9:16，请查看 contact.jpg 检查构图。')
    W,H = (720,1280) if w>=720 else (480,854)
    filt = f'fps=24,scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1'
    cmd = ff()+['-i',local(path),'-map','0:v:0','-an','-vf',filt,'-frames:v',str(nominal+26),
                '-pix_fmt','bgr24','-f','rawvideo','pipe:1']
    frames = []
    with sp.Popen(cmd,stdout=sp.PIPE) as p:
        while True:
            data = p.stdout.read(H*W*3)
            if not data:
                break
            frames.append(np.frombuffer(data,np.uint8).reshape(H,W,3))
        if p.wait():
            raise ValueError('视频解码失败，请检查原片')
    if abs(len(frames)-nominal)>24:
        raise ValueError(f'素材应为约 {nominal//24} 秒，请先剪出所需动作区间。')
    return frames


def save(path, im):
    ok, data = cv.imencode(path.suffix,im)
    if not ok:
        raise ValueError(f'图片编码失败 {path.name}')
    data.tofile(str(path))


def check(rows):
    end = 0
    if len(rows)!=12:
        raise ValueError('双造型模板需要 12 个镜头')
    for k,r in enumerate(rows):
        a,b,c,d = [r[t] for t in ('start','shutter','still','end')]
        if not all(type(z) is int for z in (a,b,c,d,r['source_pick'],r['source_start'])):
            raise ValueError('帧号必须为整数')
        if not (a==end and a+5<=b<c<d<=1350 and d-c>=3):
            raise ValueError(f'第 {k+1} 行时间无效或镜头未首尾相接')
        tag = 'red' if k<6 else 'green'
        if not isinstance(r['pose'],str) or not r['pose'] or r['pose'].lstrip()[:1] in ('=', '+', '-', '@'):
            raise ValueError('请填写简短的动作名称')
        if r['clip']!=tag or r['fx'] not in ['iris','flash','flip','sweepR','sweepL','film']:
            raise ValueError('请检查造型顺序及转场名')
        if not 0<=r['source_start']<r['source_pick']<SIZES[tag]:
            raise ValueError('动作时间超出原素材')
        if k%6 and rows[k-1]['source_pick']>=r['source_start']:
            raise ValueError('同一造型内的动作片段应顺序排列且互不重叠')
        end = d
    return end


def sync(rows,audio):
    # Snap only the shutter window. Leave overall length and scene boundary intact.
    total = rows[-1]['end']
    data = sp.check_output(ff()+['-i',local(audio),'-map','0:a:0','-vn','-t',str(total/FPS),
                       '-ac','1','-ar','12000','-f','f32le','pipe:1'])
    x = np.frombuffer(data,dtype='<f4')
    if len(x)<400*total-1200:
        print('音轨短于视频，超出部分保留模板节奏，片尾静音。')
    if len(x)<800 or np.max(np.abs(x))<.0002:
        raise ValueError('音轨过短或接近静音，无法自动跟拍。请换音轨或去掉 --snap。')
    blocks = np.lib.stride_tricks.sliding_window_view(np.pad(x,(400,400)),800)[::100]
    spec = np.log1p(abs(np.fft.rfft(blocks*np.hanning(800),axis=1)))
    onset = np.maximum(0,np.diff(spec,axis=0)).sum(axis=1)
    for r in rows:
        k = r['shutter']
        if 4*k+13>=len(onset):
            continue
        ii = np.arange((k-3)*4,(k+3)*4+1)
        score = onset[ii]*(1-.25*np.abs(ii-k*4)/12)
        if score.max()<max(1e-5,1.35*np.median(onset)):
            continue
        delta = round(ii[score.argmax()]/4)-k
        if r['start']+5<=k+delta and r['still']+delta<=r['end']-6:
            r['shutter'] += delta
            r['still'] += delta
    check(rows)


def blend(a,b,t):
    return cv.addWeighted(a,1-t,b,t,0)


def tween(fr,q,cache):
    i = int(q)
    t = q-i
    if t<.07 or i+1>=len(fr):
        return fr[i]
    if t>.93:
        return fr[i+1]
    if cache.get('i')!=i:
        a,b = (cv.cvtColor(fr[j],cv.COLOR_BGR2GRAY) for j in (i,i+1))
        flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_FAST)
        grid = np.indices(a.shape,dtype=np.float32)[::-1].transpose(1,2,0).copy()
        cache.update(i=i,grid=grid,f=flow.calc(a,b,None),b=flow.calc(b,a,None))
    def warp(im,f):
        return cv.remap(im,cache['grid']-f,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
    return blend(warp(fr[i],cache['f']*t),warp(fr[i+1],cache['b']*(1-t)),t*t*(3-2*t))


def transition(last,photo,mode,n):
    h,w = photo.shape[:2]
    y,x = np.ogrid[0:1:complex(h),0:1:complex(w)]
    for j in range(n):
        t = (j+1)/(n+1)
        if mode=='iris':
            frame = last if t<.5 else photo
            field = (.63*x+.37*(1-y)) if t<.5 else (.63*(1-x)+.37*y)
            yield u8(frame*np.clip((abs(2*t-1)*1.28-field)*18,0,1)[:,:,None])
        elif mode=='flash':
            yield cv.convertScaleAbs(last if t<.5 else photo,alpha=.76,beta=125 if t<.5 else 72)
        elif mode=='film':
            gray = cv.cvtColor(cv.cvtColor(photo,cv.COLOR_BGR2GRAY),cv.COLOR_GRAY2BGR)
            yield blend(gray,photo,t*t)
        elif mode=='flip':
            M = cv.getRotationMatrix2D((w/2,h/2),-9*t*t,1)
            M[1,2] += h*(t**2)
            yield cv.warpAffine(last,M,(w,h),dst=photo.copy(),borderMode=cv.BORDER_TRANSPARENT)
        else:
            direction = 1 if mode=='sweepR' else -1
            M = np.float32([[1,0,direction*t*w],[0,1,0]])
            yield cv.warpAffine(cv.blur(last,(max(3,w//35),1)),M,(w,h),
                                dst=photo.copy(),borderMode=cv.BORDER_TRANSPARENT)


def writer(file, width, length, audio):
    height = round(width*16/9)
    cmd = ff()+['-n','-f','rawvideo','-pix_fmt','bgr24','-s',f'{width}x{height}',
                '-framerate','30','-i','pipe:0']
    if audio:
        cmd += ['-i',local(audio),'-map','0:v:0','-map','1:a:0','-c:a','aac','-b:a','192k',
                '-af','apad','-t',str(length/FPS)]
    else:
        cmd += ['-map','0:v:0','-an']
    cmd += ['-map_metadata','-1','-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p',
            '-c:v','libx264','-crf','16','-preset','fast','-colorspace','bt709','-color_trc','bt709',
            '-color_primaries','bt709','-movflags','+faststart',str(file)]
    return sp.Popen(cmd,stdin=sp.PIPE)


def render(p,r,fr,first,picked,photo):
    nt = r['shutter']-r['start']
    cache = {}
    for j in range(nt):
        t = j/(nt-1)
        q = first+(picked-first)*(.70*t+.30*t*t*(3-2*t))
        im = live(tween(fr,min(q,picked),cache),r['clip']=='red')
        last = cv.resize(im,photo.shape[1::-1],interpolation=cv.INTER_CUBIC)
        p.stdin.write(last.tobytes())
    for f in transition(last,photo,r['fx'],r['still']-r['shutter']):
        p.stdin.write(f.tobytes())
    for _ in range(r['end']-r['still']):
        p.stdin.write(photo.tobytes())


def label(pic, text, selected=False):
    im = pic.copy()
    cv.rectangle(im,(0,0),(im.shape[1]-1,25),(39,102,48) if selected else (35,33,33),-1)
    cv.putText(im,text,(6,18),cv.FONT_HERSHEY_SIMPLEX,.49,(255,255,255),1,cv.LINE_AA)
    return im


def run(args):
    rows = json.loads(Path(args.plan).read_text(encoding='utf-8'))
    total = check(rows)
    if args.audio:
        local(args.audio)
    if args.snap:
        if not args.audio:
            raise ValueError('--snap 需要指定本地 --audio')
        sync(rows,args.audio)
    locks = {}
    for item in args.pick:
        k,v = map(int,item.split('='))
        if not 1<=k<=12:
            raise ValueError('--pick 应填写 1 至 12 的镜头号')
        locks[k] = v
    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError('请选择新的空输出目录，以免覆盖已有成片')
    for tag in SIZES:
        local(getattr(args,tag))
    if args.retouch and not Path(args.retouch).is_dir():
        raise ValueError('--retouch 应指向精修图片目录')
    restore = None
    if args.weights:
        from restore import Restore
        restore = Restore(local(args.weights))
    h = round(args.width*16/9)
    with ExitStack() as stack:
        segmenter = None
        if args.segment:
            import mediapipe as mp
            try:
                segmenter = stack.enter_context(mp.solutions.selfie_segmentation.SelfieSegmentation(0))
            except (AttributeError,RuntimeError) as err:
                raise ValueError('当前环境不支持可选分割，请去掉 --segment 后使用内置前景估计。') from err
        for folder in ['original','photos','candidates']:
            (out/folder).mkdir(exist_ok=True,parents=True)
        (out/'timing.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
        table = csv.writer(stack.enter_context((out/'timing.csv').open('w',newline='',encoding='utf-8-sig')))
        table.writerow(['shot','clip','target_pose','source_in_24','source_pick_24','face_found',
                        'in_30','shutter_30','still_30','end_exclusive_30','shutter_s','still_s',
                        'hold_s','fx','before_face_luma','after_face_luma','process'])
        mp4 = out/'reel.mp4'
        temp = out/'rendering.mp4'
        if not args.stills_only:
            enc = stack.enter_context(writer(temp,args.width,total,args.audio))
        contact,compare = [],[]
        for tag in SIZES:
            fr = source(getattr(args,tag),SIZES[tag])
            factor = (len(fr)-1)/(SIZES[tag]-1)
            if abs(len(fr)-SIZES[tag])<=2:
                factor = 1
            prev = -1
            for i,r in enumerate(rows,1):
                if r['clip']!=tag:
                    continue
                ident = f'{i:02d}'
                center = round(r['source_pick']*factor)
                first = max(prev+1,round(r['source_start']*factor))
                n = 5 if tag=='red' else 10
                next_center = round(rows[i]['source_pick']*factor) if i%6 else len(fr)+n
                high = min(len(fr)-1,center+n,(center+next_center-2)//2)
                low = max(first+1,center-n)
                if not low<=center<=high:
                    raise ValueError(f'镜头 {i} 的选帧范围不足，请调整源帧时间')
                chosen,face,choices,detected = choose(fr,center,low,high,locks.get(i))
                prev = chosen
                sheet = [label(pic,f'{ident}  /  {idx}',idx==chosen) for idx,pic in choices]
                save(out/'candidates'/f'{ident}.jpg',np.hstack(sheet))
                im = fr[chosen]
                raw,photo = print_photo(im,face,args.width,tag=='red',segmenter,restore,args.flash)
                process = 'x4plus-detail' if restore else 'local-enhance'
                replacement = Path(args.retouch or '.')/f'{ident}.png'
                if args.retouch and replacement.is_file():
                    photo = cv.imdecode(np.fromfile(str(replacement),np.uint8),cv.IMREAD_COLOR)
                    if photo is None or photo.shape!=raw.shape:
                        raise ValueError(f'{ident}.png 需与输出尺寸一致')
                    process = 'external'
                save(out/'original'/f'{ident}.png',im)
                save(out/'photos'/f'{ident}.png',photo)
                scaled = tuple(round(a*args.width/im.shape[1]) for a in face)
                before,after = [crop(p,scaled,208) for p in [raw,photo]]
                mean = lambda pic: round(float(cv.cvtColor(pic[54:154,54:154],cv.COLOR_BGR2GRAY).mean()),1)
                table.writerow([ident,tag,r['pose'],first,chosen,int(detected),r['start'],r['shutter'],
                    r['still'],r['end'],round(r['shutter']/30,3),round(r['still']/30,3),
                    round((r['end']-r['still'])/30,3),r['fx'],mean(before),mean(after),process])
                compare.append(np.hstack([label(before,ident+'   RAW'),label(after,'FLASH',True)]))
                contact.append(label(cv.resize(photo,(216,384),interpolation=cv.INTER_AREA),
                                     f"{ident}   {r['still']/30:.2f}s"))
                print(f"{ident} {tag} frame {chosen} | {mean(before)} -> {mean(after)}",
                      '' if detected else '注意：未识别人脸，请人工核对',flush=True)
                if not args.stills_only:
                    render(enc,r,fr,first,chosen,photo)
            del fr
        save(out/'contact.jpg',np.vstack([np.hstack(contact[j:j+4]) for j in range(0,12,4)]))
        save(out/'compare.jpg',np.vstack([np.hstack(compare[j:j+3]) for j in range(0,12,3)]))
        if not args.stills_only:
            enc.stdin.close()
            if enc.wait():
                raise ValueError('导出失败，请核对 FFmpeg 和音轨')
            report = sp.check_output(ff()+['-i',str(temp),'-progress','pipe:1','-nostats','-f','null','-'])
            if f'frame={total}' not in report.decode().splitlines():
                raise ValueError('导出帧数与时间表不同')
            temp.rename(mp4)
            print(f'{total} 帧 / {total/30:g} 秒 /', '本地音轨' if args.audio else '静音')
    print('完成',out)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('red','green','out'):
        p.add_argument('--'+name,required=True)
    p.add_argument('--plan',default=ROOT/'assets'/'timeline.json')
    p.add_argument('--audio',help='user-supplied local soundtrack, starting at zero')
    p.add_argument('--snap',action='store_true',help='align near audio transients within 3 frames')
    p.add_argument('--pick',action='append',default=[],metavar='SHOT=FRAME')
    p.add_argument('--retouch',help='optional folder containing finished 01.png … 12.png')
    p.add_argument('--weights',help='local RealESRGAN_x4plus.pth')
    p.add_argument('--segment',action='store_true',help='use optional MediaPipe 0.10.21')
    p.add_argument('--width',type=int,choices=[540,720,1080],default=1080)
    p.add_argument('--flash',type=float,default=1.)
    p.add_argument('--stills-only',action='store_true')
    args = p.parse_args()
    if not 0<=args.flash<=1.3:
        p.error('--flash 范围为 0 至 1.3')
    try:
        run(args)
    except (ValueError,FileNotFoundError,ImportError,sp.CalledProcessError) as error:
        p.error(str(error))
