"""Procedural stars and independent native support for a known dither demonstration."""
from datetime import datetime,timedelta,timezone

import numpy as np

from .frame import Frame, Scene

WIDTH,HEIGHT=466,288
TRAINING_SOURCE="nightwitness-dither-a9-v1"
TRAINING_LABEL="A-9 · Synthetic night exposures"


def sky_image(index):
    rng=np.random.default_rng(1129)
    y,x=np.indices((HEIGHT,WIDTH))
    shift=(0,5,5,-4)[index]
    cloud=np.exp(-((x-shift-233)**2/(2*116**2)+(y-147)**2/(2*51**2)))
    haze=np.exp(-((x-shift-300)**2/(2*67**2)+(y-184)**2/(2*33**2)))
    veil=np.sin((x-shift)/29+y/33)*cloud
    image=np.zeros((*y.shape,3))+[27,32,45]
    image+=cloud[...,None]*[72,70,92]+haze[...,None]*[35,23,38]+veil[...,None]*[12,9,19]
    stars=np.column_stack((rng.integers(14,WIDTH-15,121), rng.integers(14,HEIGHT-15,121),
                          rng.uniform(37,193,121), rng.uniform(.45,1.45,121)))
    stars=np.vstack((stars,[193.,126.,228.,1.10],[325.,151.,203.,1.25]))
    for cx,cy,strength,width in stars:
        radius=max(3,int(4*width))
        cx=int(cx)+shift
        cy=int(cy)
        x0,x1=max(0,cx-radius),min(WIDTH,cx+radius+1)
        y0,y1=max(0,cy-radius),min(HEIGHT,cy+radius+1)
        distance=(x[y0:y1,x0:x1]-cx)**2+(y[y0:y1,x0:x1]-cy)**2
        dot=strength*np.exp(-distance/(2*width**2))
        image[y0:y1,x0:x1]+=dot[...,None]*[1,.95,.86]
    image[206,136]=[236,234,230]
    image+=np.random.default_rng(1245+index).normal(0,1.02,size=y.shape)[...,None]
    return np.uint8(np.rint(np.clip(image,0,255)))


def survey_frames():
    start=datetime(2026,11,28,8,38,tzinfo=timezone.utc)
    names=("A-9 · First exposure","A-9 · Dither +5","A-9 · Dither with native loss","A-9 · Background reference")
    frames=[]
    for i,name in enumerate(names):
        valid=np.ones((HEIGHT,WIDTH),dtype=bool)
        if i==2:
            valid[121:130,194:202]=False
        metadata=Scene.read({"name":name,"captured_at":(start+timedelta(minutes=i*5)).isoformat(),
            "orientation":"upright","light_mode":"unrecorded","instrument":"Synthetic night camera",
            "specimen_kind":"sky-original" if i==0 else "sky-dither" if i<3 else "background-reference",
            "specimen_part":"star-field" if i<3 else "background-patch","mm_per_pixel":.018,
            "notes":"Procedural star field; offset is given as a detector displacement, not fitted."},synthetic=True)
        frames.append(Frame(sky_image(i),valid,metadata))
    return frames
