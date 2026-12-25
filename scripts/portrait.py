"""Local portrait selection and flash print. All coordinates refer to the working video."""
import cv2 as cv
import numpy as np

cv.setNumThreads(3)
CASCADE = cv.CascadeClassifier(cv.data.haarcascades+'haarcascade_frontalface_alt2.xml')


def u8(a):
    return np.clip(a, 0, 255).astype('uint8')


def detect(gray):
    h, w = gray.shape
    s = 360/w
    small = cv.resize(gray, (360, round(h*s)), interpolation=cv.INTER_AREA)
    faces = CASCADE.detectMultiScale(cv.equalizeHist(small), 1.08, 4, minSize=(44,44))
    choices = [(int((a+b/2)/s), int((c+d/2)/s), int(b/s))
               for a,c,b,d in faces if .11*h < (c+d/2)/s < .66*h]
    if choices:
        return max(choices, key=lambda p: p[2]-.23*abs(p[0]-w/2)-.12*abs(p[1]-.32*h))


def tilted(gray):
    h,w = gray.shape
    hits = []
    for k in (22,-22,37,-37):
        m = cv.getRotationMatrix2D((w/2,h*.32),k,1)
        tmp = cv.warpAffine(gray,m,(w,h),borderMode=cv.BORDER_REFLECT)
        box = detect(tmp)
        if box is not None:
            x,y = cv.invertAffineTransform(m) @ [box[0],box[1],1]
            if .09*w < x < .91*w and .09*h < y < .65*h:
                hits.append((round(x),round(y),box[2]))
    if hits:
        return max(hits,key=lambda b:b[2]-.24*abs(b[0]-.5*w)-.13*abs(b[1]-.32*h))


def crop(img, face, size=180):
    x,y,w = face
    r = max(16, int(w*.66))
    return cv.resize(cv.getRectSubPix(img, (2*r,2*r), (float(x),float(y))),
                     (size,size), interpolation=cv.INTER_CUBIC)


def choose(fr, center, low, high, lock=None):
    # Rank with the same ROI size over each window so background lights cannot win.
    ids = list(range(low,high+1))
    if not ids:
        raise ValueError('动作窗口过短，请检查素材长度或时间表')
    if lock is not None and lock not in ids:
        raise ValueError(f'手动帧 {lock} 必须位于 {low} 至 {high} 之间')
    gray = {i:cv.cvtColor(fr[i],cv.COLOR_BGR2GRAY) for i in ids}
    found = {}
    for i in sorted(set(ids[::3]+[ids[-1],center])):
        box = detect(gray[i])
        if box is not None:
            found[i] = box
    # Retry roll angles when the upright detector only finds lights at the edge.
    w = gray[center].shape[1]
    if (len(found)*5 < len(ids) or
            np.median([abs(b[0]-.5*w) for b in found.values()])>.23*w):
        for i in sorted(set(ids[::4]+[center,ids[-1]])):
            box = tilted(gray[i])
            if box and (i not in found or box[2]>found[i][2]*.8):
                found[i] = box
    found = dict(sorted(found.items()))
    if found:
        m = np.median(list(found.values()),axis=0)
        found = {i:p for i,p in found.items() if .60*m[2]<p[2]<1.5*m[2]
                 and abs(p[0]-m[0])<m[2] and abs(p[1]-m[1])<m[2]}
    def face(i):
        if not found:
            h,w = gray[i].shape
            return (w//2,round(h*.315),round(w*.29))
        return tuple(round(float(np.interp(i,list(found),v))) for v in zip(*found.values()))
    scores = []
    for i in ids:
        box = face(i)
        region = crop(gray[i],box)
        eyes = region[48:93,35:145]
        sharp = cv.Laplacian(cv.GaussianBlur(eyes,(3,3),.55),cv.CV_32F).std()
        edge = np.percentile(cv.magnitude(cv.Sobel(eyes,cv.CV_32F,1,0),
                                        cv.Sobel(eyes,cv.CV_32F,0,1)),93)
        speed = np.mean([cv.absdiff(region,crop(gray[j],box)).mean()
                         for j in (i-1,i+1) if j in gray] or [0])
        proximity = 1 - .24*abs(i-center)/max(1,center-low,high-center)
        clipped = np.mean((eyes<6)|(eyes>248))
        score = (sharp+.05*edge)*proximity/(1+.025*speed+clipped)
        scores.append((float(score), i))
    ranked = [i for _,i in sorted(scores, reverse=True)]
    picked = ranked[0] if lock is None else lock
    # Include the two neighbours and the best other alternatives.
    ids = list(dict.fromkeys([picked,center,picked-1,picked+1]+ranked))
    ids = [i for i in ids if i in gray][:5]
    return picked,face(picked),[(i,crop(fr[i],face(i))) for i in ids],bool(found)


def mask_for(im, face, segmenter):
    h,w = im.shape[:2]
    x,y,d = face
    yy,xx = np.ogrid[:h,:w]
    def oval(px,py,r,s):
        return np.exp(-((xx-px)/r)**2-((yy-py)/s)**2).astype('f')
    skin = oval(x,y,d*.70,d*.83)
    body = oval(x,y+d*1.62,d*1.01,d*2.2)
    hair = oval(x,y-d*.33,d*.75,d*1.08)
    if segmenter is not None:
        mask = segmenter.process(cv.cvtColor(im,cv.COLOR_BGR2RGB)).segmentation_mask
        broad = cv.GaussianBlur(mask, (0,0), max(3,w/94))*.95 + .16*hair + .06*body
    else:
        # A soft mask estimated from the actual image, with an oval as fallback.
        m = np.full((h,w),cv.GC_PR_BGD,'uint8')
        m[(hair>.27)|(body>.31)] = cv.GC_PR_FGD
        m[(skin>.67)|(body>.86)] = cv.GC_FGD
        m[:3] = m[:,-3:] = m[:,:3] = cv.GC_BGD
        cv.setRNGSeed(31)
        cv.grabCut(im,m,None,None,None,2,cv.GC_INIT_WITH_MASK)
        cut = cv.GaussianBlur((m%2).astype('f'), (0,0), max(5,w/58))
        broad = .73*cut + .30*np.maximum(hair,body)
    return np.clip(broad+.54*skin,0,1),skin


def live(im, red):
    # Preserve bright green and warm indoor bulbs without a white veil.
    x = np.arange(256,dtype='f')/255
    m = x*(1-x)
    lift = [.27,.31,.45] if red else [.08,.17,.25]
    lut = np.stack([x+k*m for k in lift],axis=1)
    return cv.LUT(im,u8(lut*255+.5).reshape(256,1,3))


def print_photo(im, face, width, red, segmenter, restore, flash):
    matte,skin = mask_for(im,face,segmenter)
    s = min(3, max(1, int(np.ceil(width/im.shape[1]))))
    full = restore.detail(im,face,s) if restore else im
    size = (width,round(width*16/9))
    raw = cv.resize(im,size,interpolation=cv.INTER_LANCZOS4)
    enhanced = cv.resize(full,size,interpolation=cv.INTER_LANCZOS4)
    mask = cv.resize(matte,size)[:,:,None]
    skin = cv.resize(skin,size)[:,:,None]
    # Shoulder curve protects highlights on snow, glasses and fur trim.
    knots = [0,15,35,65,96,133,160,195,222,245,255]
    def curve(points):
        return cv.LUT(enhanced,np.asarray([np.interp(i,knots,points) for i in range(256)],'uint8'))
    front = curve([5,20,51,94,138,183,214,240,250,254,255])
    back = curve([2,10,23,44,65,90,113,146,179,222,242])
    base = back.astype('f')*(1-mask)+front.astype('f')*mask
    base += skin*np.array([4,8,12] if red else [3,8,10],np.float32)
    c = enhanced.astype('f')
    z = c+flash*(base-c)
    z = z + (z-cv.GaussianBlur(z,(0,0),max(.7,width/720)))*(.26 if restore else .42)
    photo = u8(z)
    return raw,photo
