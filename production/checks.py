"""Independent checks on the staged game format, including every material and cue."""
from pathlib import Path
import re, wave, struct, hashlib
import numpy as np
from PIL import Image
from src.codec import nmf, decoded
from src.design import BUS, AX, ID, KEY, MAT

def check():
    if not __debug__:
        raise RuntimeError("Run without Python -O")
    assert ID=='900000305' and KEY=='bm305_o305_city_bus'
    cfg=Path('workshopconfig.ini').read_text().splitlines()
    assert [s for s in cfg if s.startswith('$ITEM_ID')]==['$ITEM_ID '+ID]
    assert [s for s in cfg if s.startswith('$OBJECT_VEHICLE')]==['$OBJECT_VEHICLE '+KEY]
    assert '$ADD_CUSTOM_SOUNDS3D customsounds3d.ini' in cfg and '$VISIBILITY 2' in cfg
    script=(BUS/'script.ini').read_text().splitlines()
    for s in ['$SOUND_PARAMS_WORKSHOP custom_params.ini','$MOVEMENT_SPEED 70','$AVAILABLE 1970 1973',
              '$LOD1 lod1.nmf','$LODDISTANCE1 140','$MOVEMENT_POWER_KW 141','$MOVEMENT_EMPTY_WEIGHT 8.9',
              '$RESOURCE_CAPACITY 90','$RESOURCE_TRANSPORT_TYPE RESOURCE_TRANSPORT_PASSANGER']:
        assert s in script,s
    assert not any(s.startswith('$SOUND_PARAMS ') for s in script)
    params=(BUS/'custom_params.ini').read_text()
    sound=Path('customsounds3d.ini').read_text()
    assert re.findall(r'gear\d_maxspeed (\d+)',params)==['13','24','42','70']
    links=re.findall(r'^\$TEXT sound_(\w+) (\d+)/(\w+)$',params,re.M)
    assert len(links)==6 and {a for a,b,c in links}=={'engine','engine_start','engine_stop','engine_gearup','engine_geardown','horn'}
    assert len(re.findall(r'^\$EVENT3D ',sound,re.M))==6
    waves={}
    for name,number,event in links:
        assert number==ID
        match=re.findall(r'^\$EVENT3D '+event+r'\n(?:[^\n]+\n){4}(sounds/\w+\.wav)$',sound,re.M)
        assert len(match)==1,(name,match)
        with wave.open(match[0],'rb') as f:
            assert (f.getframerate(),f.getsampwidth(),f.getnchannels())==(44100,2,1)
            data=np.frombuffer(f.readframes(f.getnframes()),'<i2').astype(float)
        assert data.std()>900 and abs(data).max()<32767
        if name=='engine':assert abs(data[-1]-data[0])<np.std(np.diff(data))
        waves[name]=match[0]
    assert len(set(waves.values()))==6
    assert len({hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in waves.values()})==6
    mtl=(BUS/'material.mtl').read_text().splitlines()
    assert mtl[0]=='$SUBMATERIAL '+MAT
    for i,(stem,size) in enumerate([('enamel',1024),('surface',512),('relief',1024)]):
        path=Path('textures',stem+'.dds')
        assert f'$TEXTURE_MTL {i} ../{path}' in mtl
        raw=path.read_bytes()
        assert raw[:4]==b'DDS ' and raw[84:88]==b'DXT1'
        assert struct.unpack_from('<2I',raw,12)==(size,size)
        assert struct.unpack_from('<I',raw,28)[0]==size.bit_length()
        assert len(raw)==128+sum(8*max(1,(size>>j)//4)**2 for j in range(size.bit_length()))
        with Image.open(path) as image:
            assert np.asarray(image.convert('RGB')).std()>5
        with Image.open(Path('production/masters',stem+'.png')) as image:
            assert image.size==(4096,4096)
            image.verify()
    for p,shape in [(BUS/'preview.dds',(256,256)),(BUS/'preview_side.dds',(256,128)),
                    ('previewimage.png',(1280,768)),('production/views.png',(1536,1552))]:
        with Image.open(p) as im:
            assert im.size==shape and np.asarray(im.convert('RGB')).std()>8
            if str(p).endswith('.dds'):assert im.convert('RGBA').getextrema()[3]==(0,255)
    models={}
    for level,lower,upper in [('main',6000,10000),('lod1',1000,2000)]:
        path=BUS/(level+'.nmf')
        tris,mats=decoded(path,True)
        assert lower<=len(tris)<=upper and mats==[MAT]
        parts=list(nmf(path.read_bytes()))
        assert [item[0] for item in parts]==['body','tire1Shape','tire2Shape']
        body=parts[0][1][0]
        if level=='main':
            lamps=[line.split() for line in script if line.startswith('$LIGHT_')]
            assert len(lamps)==4
            for _,x,y,z in lamps:
                assert np.linalg.norm(body-np.array([x,y,z],float),axis=1).min()<.13
        for j,z in enumerate(AX):
            vs=parts[j+1][1][0]
            for d in [-1,1]:
                x,y,s=vs[vs[:,0]*d>0].T
                assert abs(y.min())<1e-5 and abs(y.max()-1.01)<1e-5
                assert abs((s.max()+s.min())/2-z)<1e-5
                assert np.allclose(np.hypot(y-.505,s-z).max(),.505,atol=1e-5)
        assert abs(AX[0]-AX[1]-5.6)<1e-6
        models[level]={'triangles':len(tris),'uv_sha256':hashlib.sha256(tris[:,:,3:5].astype('<f').tobytes()).hexdigest()}
    return {'geometry':models,'local_sound_routes':waves,'gear_limits_kmh':[13,24,42,70],
            'maps_with_mipmaps':3,'master_pixels':4096,'wheels_grounded':True,'lamp_positions_checked':4}
