"""In-memory, lossless sprite projects. Open only the manifest and the original PNG."""
import base64
import hashlib
import io
import json
import re
import zipfile
import zlib

import numpy as np
from flask import jsonify, request, send_file
from PIL import Image

from app import (InputValidationError, MAX_UPLOAD_BYTES, bytes_to_data_url,
                 image_to_png_bytes, validate_and_load_png)

from .tint import parse_style, tint

FORMAT = 'pixel-layers/1'
MAX_LAYERS = 32
MANIFEST_BYTES = 160 * 1024


def png(a):
    return image_to_png_bytes(Image.fromarray(a))


def packed(mask):
    return base64.b64encode(np.packbits(mask).tobytes()).decode('ascii')


def parse_json(raw):
    if len(raw)>MANIFEST_BYTES:
        raise InputValidationError('项目清单过大。')
    try:
        doc=json.loads(raw)
    except (ValueError,RecursionError,UnicodeError) as error:
        raise InputValidationError('无法读取图层清单。') from error
    if not isinstance(doc,dict) or doc.get('format')!=FORMAT:
        raise InputValidationError('请选择本编辑器保存的图层项目。')
    return doc


def open_project(raw):
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            names=z.namelist()
            if len(names)>MAX_LAYERS+6:
                raise InputValidationError('项目文件数量超出限制。')
            def read(name,limit):
                if names.count(name)!=1:
                    raise InputValidationError('项目缺少原图或清单，或文件重名。')
                item=z.getinfo(name)
                if (item.file_size>limit or item.flag_bits&1 or
                        item.compress_type not in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED)):
                    raise InputValidationError('项目过大、已加密或压缩格式不受支持。')
                with z.open(item) as f:
                    b=f.read(limit+1)
                if len(b)>limit or len(b)!=item.file_size:
                    raise InputValidationError('项目内容不完整。')
                return b
            source=read('source.png',MAX_UPLOAD_BYTES)
            doc=parse_json(read('project.json',MANIFEST_BYTES))
            if doc.get('source_sha256')!=hashlib.sha256(source).hexdigest():
                raise InputValidationError('项目原图与清单不一致。')
            return source,doc
    except InputValidationError:
        raise
    except (zipfile.BadZipFile,OSError,RuntimeError,ValueError,EOFError,zlib.error) as error:
        raise InputValidationError('项目损坏或格式不正确，请重新选择 ZIP。') from error


def render(raw,doc,read_mask,read_clicks,recolor):
    image,_=validate_and_load_png(raw)
    rgba=np.array(image)
    visible=rgba[...,3]>0
    occupied=np.zeros_like(visible)
    merged=rgba.copy()
    items=doc.get('layers')
    active=doc.get('active')
    if not isinstance(items,list) or not 1<=len(items)+(active is not None)<=MAX_LAYERS:
        raise InputValidationError(f'请保留 1 到 {MAX_LAYERS} 个图层。')
    layers=[]
    exports=[]
    for i,record in enumerate(items+([active] if active is not None else [])):
        if not isinstance(record,dict):
            raise InputValidationError('图层内容无效。')
        name=record.get('name')
        color=record.get('color')
        style=parse_style(record.get('style'))
        if not isinstance(name,str) or not 1<=len(name.strip())<=32 or not name.isprintable():
            raise InputValidationError('图层名称需为 1 到 32 个可显示字符。')
        if color is not None and (not isinstance(color,str) or not re.fullmatch('#[a-fA-F0-9]{6}',color)):
            raise InputValidationError('图层颜色格式无效。')
        def mask_field(key):
            value=record.get(key,'')
            if not isinstance(value,str):
                raise InputValidationError('图层选区格式无效。')
            result=read_mask(value,visible)
            if value and packed(result)!=value:
                raise InputValidationError('选区包含透明背景或数据不规范。')
            return result
        mask=mask_field('mask')
        if not mask.any() or np.any(mask&occupied):
            raise InputValidationError('图层不能为空或互相重叠。')
        occupied |= mask
        edits=mask_field('protected')
        raw_clicks=record.get('clicks',[])
        if not isinstance(raw_clicks,list):
            raise InputValidationError('图层选点无效。')
        points=read_clicks(json.dumps(raw_clicks),visible,has_selection=True) if raw_clicks else []
        if any(mask[y,x]!=sign for x,y,sign in points):
            raise InputValidationError('图层选点与选区不一致。')
        clean=dict(name=name.strip(),mask=packed(mask),color=color,protected=packed(edits),
                   clicks=[dict(x=x,y=y,positive=sign) for x,y,sign in points])
        if style is not None:
            clean['style']=style
        cut=np.zeros_like(rgba)
        cut[mask]=rgba[mask]
        if color:
            merged[mask]=tint(rgba,mask,color,style,recolor)[mask]
        safe=re.sub(r'[^\w\-]+','_',name.strip())[:32]
        exports.append((f'layers/{i+1:02d}_{safe}.png',png(cut)))
        layers.append(dict(**clean,pixels=int(mask.sum()),png=bytes_to_data_url(exports[-1][1])))
    remainder=rgba.copy()
    remainder[occupied]=0
    project=dict(format=FORMAT,layers=layers[:len(items)],active=layers[-1] if active is not None else None)
    return project,exports,png(remainder),png(merged),png(rgba)


def archive(project,exports,remainder,preview,source):
    manifest=dict(format=FORMAT,source_sha256=hashlib.sha256(source).hexdigest())
    def save_record(row):
        return {k:v for k,v in row.items() if k not in ('png','pixels')}
    manifest['layers']=[save_record(row) for row in project['layers']]
    manifest['active']=save_record(project['active']) if project['active'] else None
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('project.json',json.dumps(manifest,ensure_ascii=False,separators=(',',':')))
        z.writestr('source.png',source)
        z.writestr('preview.png',preview)
        for name,b in exports:
            z.writestr(name,b)
        z.writestr('layers/00_remaining.png',remainder)
    out.seek(0)
    return out


def register_projects(server,read_mask,read_clicks,recolor):
    @server.post('/api/project/<action>')
    def project(action):
        try:
            if action=='open':
                file=request.files.get('project')
                if file is None:
                    raise InputValidationError('请选择图层项目 ZIP。')
                source,doc=open_project(file.read())
            elif action in ('export','preview'):
                file=request.files.get('image')
                source=file.read() if file is not None else b''
                doc=parse_json(request.form.get('project',''))
            else:
                return jsonify(error='无此项目操作。'),404
            rendered=render(source,doc,read_mask,read_clicks,recolor)
            project_data,_,_,preview,source=rendered
            if action=='export':
                return send_file(archive(*rendered),mimetype='application/zip',
                                 as_attachment=True,download_name='layers.zip',max_age=0)
            if action=='preview':
                return jsonify(png=bytes_to_data_url(preview))
            return jsonify(project=project_data,image=bytes_to_data_url(source),png=bytes_to_data_url(preview))
        except InputValidationError as error:
            return jsonify(error=str(error)),400
