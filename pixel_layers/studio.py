"""Deterministic pixel regions, s-t cut and directional edits for the optional studio."""
import numpy as np
from scipy.ndimage import label
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
from .patch_guard import guard
from .fusion import adjust,CorrectionPolicy

Y,X=np.indices((64,64))
POLICY=CorrectionPolicy(.50,.68,.14,.07,1,22)


def island(mask,x,y):
    if not mask[y,x]:
        return np.zeros_like(mask)
    components,_=label(mask,np.ones((3,3),np.uint8))
    return components==components[y,x]


def palette(image,x,y,tolerance):
    rgb=image[...,:3].astype(np.float32)
    span=np.ptp(rgb,axis=2)
    centered=rgb-rgb.mean(2,keepdims=True)
    chroma=centered/np.maximum(np.linalg.norm(centered,axis=2,keepdims=True),1e-5)
    sim=chroma@chroma[y,x]
    distance=np.linalg.norm(rgb-rgb[y,x],axis=2)
    light=rgb@np.array([.2126,.7152,.0722],np.float32)
    if span[y,x]<18:
        similar=(span<18+tolerance*.28)&(np.abs(light-light[y,x])<35+tolerance*1.6)
    else:
        similar=(span>=np.maximum(10,span[y,x]*.09))&(sim>=np.cos(np.deg2rad(9+.64*tolerance)))
    return distance,similar|(distance<=tolerance*.5)


def lattice(image):
    # A true integer enlargement has all transitions on the same lattice, even after cropping.
    rows=np.flatnonzero(np.any(image[1:]!=image[:-1],axis=(1,2)))+1
    cols=np.flatnonzero(np.any(image[:,1:]!=image[:,:-1],axis=(0,2)))+1
    if min(len(rows),len(cols))<3:
        return 1,0,0
    for k in (4,3,2):
        if np.all((rows-rows[0])%k==0) and np.all((cols-cols[0])%k==0):
            return k,int(cols[0]%k),int(rows[0]%k)
    return 1,0,0


def graph_cut(image,allowed,x,y,tolerance,prior=None,radius=22):
    """Use nonnegative integer capacities. The clicked vertex is a hard foreground seed."""
    d=np.hypot(Y-y,X-x)
    nodes=island(allowed&(d<=radius),x,y)
    if nodes.sum()<2:
        return nodes
    n=int(nodes.sum())
    ids=np.full(nodes.shape,-1,np.int32)
    ids[nodes]=np.arange(n)
    color=image[...,:3].astype(np.float32)
    distance,family=palette(image,x,y,tolerance)
    appearance=np.exp(-distance/(12+tolerance*1.45))
    score=.72*appearance+.26*family+.25-.62*d/radius
    if prior is not None:
        score=.60*score+.40*prior
    score=np.clip(score[nodes],.02,.98)
    idx=np.arange(n)
    src=[np.full(n,n),idx]
    dst=[idx,np.full(n,n+1)]
    capacity=[np.rint(90*score),np.rint(90*(1-score))]
    capacity[0][ids[y,x]]=1000000
    for axis in (0,1):
        a,b=(slice(None,-1),slice(None)) if axis==0 else (slice(None),slice(None,-1))
        c,e=(slice(1,None),slice(None)) if axis==0 else (slice(None),slice(1,None))
        left,right=ids[a,b],ids[c,e]
        ok=(left>=0)&(right>=0)
        contrast=np.sum((color[a,b][ok]-color[c,e][ok])**2,axis=1)
        w=np.round(2+95*np.exp(-contrast/(2*(12+tolerance*.55)**2)))
        src.extend([left[ok],right[ok]])
        dst.extend([right[ok],left[ok]])
        capacity.extend([w,w])
    network=csr_matrix((np.concatenate(capacity).astype(np.int32),(np.concatenate(src),np.concatenate(dst))),
                       shape=(n+2,n+2))
    flow=maximum_flow(network,n,n+1)
    residual=network-flow.flow
    residual.eliminate_zeros()
    reached=breadth_first_order(residual,n,return_predecessors=False)
    flags=np.zeros(n+2,bool)
    flags[reached]=True
    result=np.zeros_like(nodes)
    result[nodes]=flags[:n]
    return island(result,x,y)


def custom_edit(image,points,previous,protected,scope,tolerance):
    x,y,add=points[-1]
    if previous[y,x]==add:
        return previous.copy()
    available=(image[...,3]>0)&~protected&(previous!=add)
    for px,py,sign in points[:-1]:
        available[py,px]=False
    available[y,x]=True
    if scope=='edge':
        region=graph_cut(image,available,x,y,tolerance,radius=16)
    else:
        distance,family=palette(image,x,y,tolerance)
        region=available&(family if scope=='family' else distance<=tolerance)
        if scope=='patch':
            region=island(region,x,y)
    result=previous.copy()
    result[region]=add
    return result


def contours(image,allowed,x,y,tolerance):
    """Broader chromatic material with enclosed highlights, and a high-contrast light island."""
    from scipy.ndimage import binary_fill_holes
    rgb=image[...,:3].astype(np.float32)
    light=rgb@np.array([.2126,.7152,.0722],np.float32)
    norm=np.maximum(rgb.max(2),1)
    sat=np.ptp(rgb,axis=2)/norm
    centered=rgb-rgb.mean(2,keepdims=True)
    chroma=centered/np.maximum(np.linalg.norm(centered,axis=2,keepdims=True),1.e-5)
    if sat[y,x]>.18:
        sim=chroma@chroma[y,x]
        cluster=allowed&(sat>=.18)&(sim>=np.cos(np.deg2rad(44+tolerance*.65)))
        body=island(cluster,x,y)
        # An enclosed streak can belong to this part even when its hue is unrelated.
        filled=binary_fill_holes(body)&allowed
        yield '含内饰',filled
    if light[y,x]>45:
        bright=light>=light[y,x]*(.94-.004*tolerance)
        yield '亮面',island(allowed&bright,x,y)
    else:
        yield '暗面',island(allowed&(light<=light[y,x]+tolerance),x,y)


def paired(image,allowed,base):
    """Reflect about the silhouette centre only when the other side agrees in color and shape."""
    xx=np.where(image[...,3]>0)[1]
    mirror=int(xx.min()+xx.max())-X
    opposite=(mirror>=0)&(mirror<64)
    mirror=mirror.clip(0,63)
    reflected=base[Y,mirror]&opposite&allowed
    distance=np.linalg.norm(image[...,:3].astype(float)-image[Y,mirror,:3],axis=2)
    matched=reflected&(distance<55)
    if matched.sum()>.60*base.sum() and (matched&~base).sum()>=4:
        return base|matched
    return base


def dominant_surface(image, foreground, protected, prediction, point, tolerance):
    """Recover fragmented neutral surfaces only when a dominant palette supports the click."""
    x, y, _ = point
    size = foreground.sum()
    if np.ptp(image[y, x, :3]) >= 18 or prediction.sum() >= .30 * size:
        return prediction
    _, family = palette(image, x, y, tolerance)
    surface = family & foreground & ~protected
    if surface.sum() >= .65 * size and (prediction & surface).sum() >= .85 * prediction.sum():
        return surface
    return prediction


def extend_patch(image, points, previous, protected, prediction, *, conservative=False):
    """Complete a local flat paint patch without crossing an opposing click."""
    x, y, add = points[-1]
    if previous[y, x] == add:
        return prediction
    same = (image == image[y, x]).all(axis=2)
    if image[y, x, :3].max() < 32:
        return prediction
    # Broad areas of a shared colour are unsafe to extend across the sprite.
    if same.sum() > .20 * np.count_nonzero(image[..., 3]):
        return prediction
    allowed = same & ~protected & (previous != add)
    distance = (X-x)**2 + (Y-y)**2
    for px, py, sign in points[:-1]:
        if sign != add:
            allowed &= distance < (X-px)**2 + (Y-py)**2
    patch = island(allowed & (distance <= 14**2), x, y)
    if conservative:
        patch = guard(patch, prediction != previous, x, y)
    prediction[patch] = add
    return prediction


def levels(image,points,main,others,protected,tolerance,extra=None):
    x,y,_=points[-1]
    allowed=(image[...,3]>0)&~protected
    allowed[y,x]=True
    dist,family=palette(image,x,y,tolerance)
    items=[]
    def offer(name,m):
        m=m&allowed
        m[y,x]=True
        if any(np.array_equal(m,old) for _,old in items):
            return
        items.append((name,m))
    offer('推荐',main)
    offer('同色系',family)
    offer('色块',island(allowed&(dist<=tolerance),x,y))
    offer('沿边界',graph_cut(image,allowed,x,y,tolerance,main))
    offer('相邻色阶',island(allowed&family,x,y))
    offer('同色全图',dist<=tolerance)
    for name,m in contours(image,allowed,x,y,tolerance):
        offer(name,m)
    offer('对称配对',paired(image,allowed,island(allowed&family,x,y)))
    if extra is not None:
        offer('双塔',extra)
    for i,m in enumerate(others):
        offer('备选'+str(i+1),m)
    offer('整件连通',island(allowed,x,y))
    offer('全部可见',allowed)
    return sorted(items,key=lambda t:int(t[1].sum()))


def twin_mask(net,image,points,previous,protected,scope,assist):
    x,y,add=points[-1]
    if previous.any() and previous[y,x]==add:
        return previous.copy()
    prob=net.prob(image,points,previous)
    result=adjust(image,points,previous,protected,prob,scope=scope,color_assist=assist,policy=getattr(net,"policy",POLICY))
    k,ox,oy=lattice(image)
    if k>1:
        # Align learned decisions to original texels, never touching locked or contrary points.
        group=((Y-oy)//k+1)*66+((X-ox)//k+1)
        change=(result!=previous)
        counts=np.bincount(group.ravel(),weights=change.ravel(),minlength=4500)
        sizes=np.bincount(group.ravel(),minlength=4500)
        chosen=(counts[group]*2>sizes[group])|(group==group[y,x])
        legal=(image[...,3]>0)&~protected&(previous!=add)
        if previous.any():
            legal&=(Y-y)**2+(X-x)**2<=(3 if scope=='fine' else 18)**2
        for px,py,_ in points[:-1]:
            legal[py,px]=False
        result=previous.copy()
        changed=chosen&legal
        changed[y,x]=True
        if previous.any():
            changed=island(changed,x,y)
        result[changed]=add
        for px,py,include in points:
            if not previous.any() and not protected[py,px]:
                result[py,px]=include
        result[y,x]=add
    return result
