"""Explicit vocabulary and example matching. Reference vectors are kept by the open tab."""
import base64
import binascii
import json
import numpy as np
from flask import request,jsonify
from PIL import Image
from app import InputValidationError,validate_and_load_png,image_to_png_bytes,bytes_to_data_url
from .workspace import packed
from .studio import palette,island

TERMS={'hair':('头发','发型','头髮','hair'),'top':('上衣','衣服','外套','胸甲','盔甲','shirt','armor'),
       'weapon':('武器','剑','刀','法杖','长枪','weapon','sword'),'footwear':('靴','鞋','足部','boots','shoes'),
       'cape':('披风','斗篷','披肩','cape','cloak'),'wings':('翅膀','羽翼','双翼','wings')}
COLORS={'红色':'#c54246','蓝色':'#425abe','深蓝':'#244785','紫色':'#8653c6','绿色':'#39956b',
        '金色':'#d99829','橙色':'#d87626','黄色':'#dec23c','粉色':'#e380aa','黑色':'#232233','白色':'#fafafa'}


def parse(text):
    import re
    key=text.strip().lower()
    colors=re.findall(r'#[0-9a-f]{6}(?![0-9a-f])',key)
    verb=re.search('改为|换成|变成|改成|涂成|改色为|换为|染成',key)
    name=key[:verb.start()] if verb else key
    remove=re.compile(r'^(请|帮我|把|将|角色的|查找|选择|选中|找到|找出|提取|的|一下|\s)+')
    name=remove.sub('',name).strip()
    color=colors[-1] if colors else None
    if verb and not color:
        color=next((v for k,v in COLORS.items() if k in key[verb.end():]),None)
        if color is None:
            raise InputValidationError('颜色未识别，请使用常见颜色名或 #RRGGBB。')
    if color:
        name=name.replace(color,'').strip()
    if not name or len(name)>32 or not name.isprintable():
        raise InputValidationError('请输入一个部件名。')
    found=[k for k,words in TERMS.items() if any(w in name for w in words)]
    if len(found)>1 or any(w in name for w in ('不要','排除','除了','除外','不含','保留','别选')):
        raise InputValidationError('暂时只支持一个部件，请先单独查找，再手动减选。')
    return name,found[0] if found else None,color


def vectors(net,image,masks):
    from vision_features import geometry,pool,SET
    from train_vision_probe import preprocess
    _,grids=net.encode(image)
    grids=grids[0].permute(1,2,0).cpu().numpy()
    g=geometry(image,masks)
    blocks=[]
    predictions=[]
    for model,features in [('dino',grids[:,:,:384]),('qwen',grids[:,:,384:])]:
        from train_vision_probe import kernel
        arrays=[g,pool(features,image,masks)]
        with np.load(SET/(model+'-ranker.npz')) as state:
            scaled=preprocess(arrays,[(state['mean0'],state['scale0']),(state['mean1'],state['scale1'])])
            blocks.append(scaled)
            predictions.append(kernel(scaled,state['ref'])@state['weights'])
    return np.concatenate(blocks,axis=1)/np.sqrt(2),np.mean(predictions,axis=0)


def register_search(app,predictor,read_mask):
    @app.post('/api/studio/<action>')
    def search(action):
        if action not in ('remember','find'):
            return jsonify(error='未知操作。'),404
        try:
            file=request.files.get('image')
            image,_=validate_and_load_png(file.read() if file else b'')
            rgba=np.array(image)
            available=rgba[...,3]>0
            available &= ~read_mask(request.form.get('reserved'),available)
            if not available.any():
                raise InputValidationError('没有可用像素。')
            query=request.form.get('query','')
            name,part,color=parse(query)
            if action=='remember':
                mask=read_mask(request.form.get('mask'),available)
                if not mask.any():
                    raise InputValidationError('请先选好一个部件。')
                z,_=vectors(predictor(),rgba,[mask])
                return jsonify(vector=base64.b64encode(z[0].astype('<f4').tobytes()).decode('ascii'),name=name)
            try:
                references=json.loads(request.form.get('references','{}'))
                if not isinstance(references,dict) or len(references)>8:
                    raise ValueError()
                ref=references.get(name)
                if ref is not None:
                    ref=np.frombuffer(base64.b64decode(ref,validate=True),dtype='<f4')
                    if ref.size!=2972 or not np.isfinite(ref).all() or np.linalg.norm(ref)>1.01:
                        raise ValueError()
            except (binascii.Error,ValueError,TypeError,RecursionError):
                raise InputValidationError('参考部件格式无效。')
            if ref is None and part is None:
                raise InputValidationError('支持头发、上衣、鞋靴、武器、披风、翅膀，也可以先记住自定义部件。')
            from vision_proposals import propose,decode,seeds,iou
            from vision_features import PARTS
            props=propose(rgba,app.test_client())
            pool=[]
            def push(m):
                m=m&available
                if m.any() and all(iou(m,v)<.98 for v in pool):
                    pool.append(m)
            for item in props:
                push(decode(item['mask']))
            if ref is not None or not pool:
                for x,y in seeds(rgba):
                    if available[y,x]:
                        distance,family=palette(rgba,x,y,32)
                        push(island(available&family,x,y))
                        push(island(available&(distance<20),x,y))
                        push(family)
            if not pool:
                raise InputValidationError('没有合适的区域，请先用鼠标选取。')
            z,pred=vectors(predictor(),rgba,pool)
            scores=z@ref if ref is not None else pred[:,PARTS.index(part)]
            chosen=[]
            for index in np.argsort(-scores,kind='stable'):
                m=pool[index]
                if any(iou(m,v)>.87 for v in chosen):
                    continue
                chosen.append(m)
                if len(chosen)==6:
                    break
            result=[]
            for rank,m in enumerate(chosen):
                png=image_to_png_bytes(Image.fromarray(np.where(m[...,None],rgba,0)))
                result.append(dict(name='首选' if rank==0 else '候选 '+str(rank+1),mask=packed(m),
                                   pixels=int(m.sum()),png=bytes_to_data_url(png)))
            return jsonify(name=name,options=result,color=color,reference=ref is not None)
        except InputValidationError as exc:
            return jsonify(error=str(exc)),400
        except (ImportError,ValueError,RuntimeError,OSError,AssertionError):
            app.logger.exception('Studio search failed')
            return jsonify(error='无法运行双塔查找，可继续点击选区。'),503
