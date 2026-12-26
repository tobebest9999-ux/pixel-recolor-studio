"""Per-layer paint parameters. Omitted parameters keep the original editor's transfer curve."""
import numpy as np
from app import InputValidationError

DEFAULTS=dict(mode='classic',strength=100,brightness=0,contrast=100,saturation=100,
              steps=6,outline=False,highlight=False)


def parse_style(raw):
    if raw is None:
        return None
    if not isinstance(raw,dict) or raw.keys()-DEFAULTS.keys():
        raise InputValidationError('换色参数格式无效。')
    p={**DEFAULTS,**raw}
    if p['mode'] not in ('classic','relative','palette','flat'):
        raise InputValidationError('换色方式无效。')
    for key,lo,hi in [('strength',0,100),('brightness',-80,80),('contrast',0,200),
                      ('saturation',0,200),('steps',2,16)]:
        if type(p[key]) is not int or not lo<=p[key]<=hi:
            raise InputValidationError('换色参数超出范围。')
    if any(type(p[k]) is not bool for k in ('outline','highlight')):
        raise InputValidationError('换色选项无效。')
    return p


def tint(rgba,mask,color,style,classic):
    p=parse_style(style)
    standard=classic(rgba,mask,color)
    if not p or p==DEFAULTS:
        return standard
    rgb=rgba[mask,:3].astype(float)
    dest=np.array([int(color[i:i+2],16) for i in (1,3,5)],float)
    weights=np.array([.2126,.7152,.0722])
    l=rgb@weights
    shade=np.zeros_like(l)
    if p['mode'] in ('relative','palette'):
        low,mid,high=np.percentile(l,[2,50,98])
        shade=np.clip((l-mid)/max(24.,high-low),-1,1)
        # Keep the main tone near the paint swatch even on predominantly white sprites.
        shade=np.clip(shade*p['contrast']/100,-1,1)
        if p['mode']=='palette':
            u,inv=np.unique(l,return_inverse=True)
            slots=min(p['steps'],len(u))
            if slots>1:
                level=np.rint(inv*(slots-1)/(len(u)-1))/(slots-1)
                shade=(level-.5)*.92*p['contrast']/100
                shade=np.clip(shade,-1,1)
        else:
            shade*=.84
    if p['mode']=='classic':
        col=standard[mask,:3].astype(float)
        col=(col-128)*p['contrast']/100+128
    else:
        col=dest+np.where(shade[:,None]<0,shade[:,None]*dest,shade[:,None]*(255-dest))
    if p['mode']=='relative' and np.ptp(l)>0:
        # Near black or white one half of a median-centred ramp has no headroom.
        # Blend in a short dark/light ramp, anchored to the endpoints of the source.
        rim = min(dest.max(), 255-dest.min())
        if rim < 48:
            tone = (l-l.min()) / np.ptp(l)
            rank = np.unique(np.round(l, 5), return_inverse=True)[1].reshape(-1)
            position = .65*tone + .35*rank/max(1,rank.max())
            span = min(94., max(40., np.ptp(l))) * p['contrast']/100
            offset = position if dest.max()<48 else position-1
            ramp = dest + offset[:, None]*span
            col = col*(rim/48) + ramp*(1-rim/48)
    gray=col@weights
    col=gray[:,None]+(col-gray[:,None])*p['saturation']/100+p['brightness']*2.55
    mixed=rgb+(np.clip(col,0,255)-rgb)*p['strength']/100
    if p['outline']:
        # Protect dark contours, including visible boundaries between adjacent parts.
        pad=np.pad(mask,1)
        interior=pad[1:-1,:-2]&pad[1:-1,2:]&pad[:-2,1:-1]&pad[2:,1:-1]
        keep=(l<36)|((l<80)&~interior[mask])
        mixed[keep]=rgb[keep]
    if p['highlight']:
        keep=(l>=245)&(np.ptp(rgb,axis=1)<20)
        mixed[keep]=rgb[keep]
    out=rgba.copy()
    out[mask,:3]=np.rint(mixed).clip(0,255).astype(np.uint8)
    return out
