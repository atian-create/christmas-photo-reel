"""Optional face detail pass for a local RealESRGAN_x4plus.pth checkpoint."""
import cv2 as cv
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def conv(a, b):
    return nn.Conv2d(a, b, 3, padding=1)


class Dense(nn.Module):
    def __init__(self):
        super().__init__()
        for i in range(5):
            setattr(self, 'conv' + str(i+1), conv(64 + 32*i, 32 if i < 4 else 64))

    def forward(self, x):
        feats = [x]
        for i in range(1, 5):
            z = getattr(self, 'conv' + str(i))(torch.cat(feats, 1) if i > 1 else x)
            feats.append(F.leaky_relu(z, .2))
        return x + .2*self.conv5(torch.cat(feats, 1))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = Dense(), Dense(), Dense()

    def forward(self, x):
        return x + .2*self.rdb3(self.rdb2(self.rdb1(x)))


class Plus(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_first = conv(3, 64)
        self.body = nn.Sequential(*[Block() for _ in range(23)])
        self.conv_body = conv(64, 64)
        self.conv_up1, self.conv_up2 = conv(64, 64), conv(64, 64)
        self.conv_hr, self.conv_last = conv(64, 64), conv(64, 3)

    def forward(self, x):
        x = self.conv_first(x)
        x = x + self.conv_body(self.body(x))
        for m in [self.conv_up1, self.conv_up2]:
            x = F.leaky_relu(m(F.interpolate(x, scale_factor=2, mode='nearest')), .2)
        return self.conv_last(F.leaky_relu(self.conv_hr(x), .2))


class Restore:
    def __init__(self, path):
        self.device = 'cuda' if torch.cuda.is_available() else (
            'mps' if torch.backends.mps.is_available() else 'cpu')
        torch.set_num_threads(min(5, torch.get_num_threads()))
        self.net = Plus()
        weights = torch.load(path, weights_only=True, map_location='cpu')
        self.net.load_state_dict(weights['params_ema'])
        self.net.eval().to(device=self.device, memory_format=torch.channels_last)
        print('Real-ESRGAN x4plus', self.device, flush=True)

    @torch.inference_mode()
    def detail(self, im, face, scale):
        # Enhance only a bounded patch. Blend high frequencies, never replace the face.
        x, y, w = face
        h, b = im.shape[:2]
        size = min(b, h, max(64, round(w*1.85)))
        x0 = max(0, min(b-size, round(x-size/2)))
        y0 = max(0, min(h-size, round(y-size/2)))
        region = im[y0:y0+size, x0:x0+size]
        if size > 256:
            region = cv.resize(region, (256, 256), interpolation=cv.INTER_AREA)
        inp = torch.from_numpy(region[:,:,::-1].copy()).to(self.device, torch.float32)
        high = self.net(inp.permute(2,0,1)[None]/255)[0]
        high = high.clamp(0,1).mul(255).byte().cpu().permute(1,2,0).numpy()[:,:,::-1]
        full = cv.resize(im, (b*scale,h*scale), interpolation=cv.INTER_LANCZOS4)
        n = size*scale
        patch = full[y0*scale:y0*scale+n, x0*scale:x0*scale+n]
        high = cv.resize(high, (n,n), interpolation=cv.INTER_AREA)
        low = lambda a: cv.GaussianBlur(a.astype('f'), (0,0), scale*1.2)
        delta = (high-low(high)) - (patch-low(patch))
        edge = np.minimum(np.arange(n), np.arange(n)[::-1])/(.18*n)
        mix = np.minimum(edge[None,:],edge[:,None]).clip(0,1)[:,:,None]
        patch[:] = np.clip(patch + .83*mix*delta, 0,255).astype('uint8')
        return full
