"""Build in an empty working directory. No vehicle files are read as inputs."""
from design import *
import model,art,sound,codec
import subprocess as sp
import numpy as np
def settings():
    Path('workshopconfig.ini').write_text(f"""$ITEM_ID {ID}
$OWNER_ID 76561197971135890
$ITEM_TYPE WORKSHOP_ITEMTYPE_VEHICLE
$VISIBILITY 2
$TAGS 0
$ADD_CUSTOM_SOUNDS3D customsounds3d.ini
$ITEM_NAME "Mercedes-Benz - O 305"
$ITEM_DESC "O 305 city bus. Route 12 to Bahnhof. Two doors, four gears and 90 passengers."
$OBJECT_VEHICLE {KEY}
$END
""")
    (BUS/'script.ini').write_text("""$TYPE VEHICLETYPE_ROAD
$LOD1 lod1.nmf
$LODDISTANCE1 140
$LIGHT_FORWARD 0.99000 0.90000 5.48700
$LIGHT_FORWARD -0.99000 0.90000 5.48700
$LIGHT_BACKWARD 1.08900 0.96000 -5.47400
$LIGHT_BACKWARD -1.08900 0.96000 -5.47400
$PARTICLE_MOVEMENT vehicle_medium 0.74200 0.25600 -5.49000
$SOUND_PARAMS_WORKSHOP custom_params.ini
$NAME_STR "Mercedes-Benz O 305 (305) - City Bus"
$COST_USD 1
$MOVEMENT_SPEED 70
$MOVEMENT_POWER_KW 141
$MOVEMENT_EMPTY_WEIGHT 8.9
$RESOURCE_TRANSPORT_TYPE RESOURCE_TRANSPORT_PASSANGER
$RESOURCE_CAPACITY 90
$AVAILABLE 1970 1973
$COUNTRY 39005
end
""")
    (BUS/'material.mtl').write_text(f"""$SUBMATERIAL {MAT}
$TEXTURE_MTL 0 ../textures/enamel.dds
$TEXTURE_MTL 1 ../textures/surface.dds
$TEXTURE_MTL 2 ../textures/relief.dds
$DIFFUSECOLOR 0.97 0.97 0.97 1.0
$SPECULARCOLOR 0.32 0.32 0.32 1.0
$AMBIENTCOLOR 0.78 0.78 0.78 1.0
$SPECULARPOWER 24.0
$END
""")
def obj(n):
    # Explicitly editable vertex positions and UVs, in addition to construction code.
    with open('masters/'+n+'.obj','w') as o:
        o.write('mtllib paint.mtl\n')
        offset=1
        for name,v,u,ii,*_ in codec.nmf((BUS/(n+'.nmf')).read_bytes()):
            o.write('o '+name+'\n')
            np.savetxt(o,v[0],fmt='v %.8f %.8f %.8f')
            np.savetxt(o,np.column_stack((u[:,0],1.-u[:,1])),fmt='vt %.8f %.8f')
            np.savetxt(o,v[1],fmt='vn %.8f %.8f %.8f')
            o.write('usemtl Enamel\n')
            for tri in ii.astype(int)+offset:o.write('f '+' '.join(f'{i}/{i}/{i}' for i in tri)+'\n')
            offset+=len(u)
    Path('masters/paint.mtl').write_text('newmtl Enamel\nKd 1 1 1\nmap_Kd enamel.png\n')
def previews():
    tex=codec.rgb(Path('textures/enamel.dds'))
    for modelname in ['main','lod1']:
        codec.decoded(BUS/(modelname+'.nmf'),True)[0].tofile(modelname)
    for i,p in enumerate(['preview','preview_side']):
        codec.picture('main',tex,i,BUS/(p+'.dds'),width=1536)
    # Project the four ground contact patches and footprint with the same camera
    # as the software renderer, so that the shadows meet the tyres.
    def view(n,i,w):
        raw=codec.render(n,tex,i,w)
        h=w if i==0 else w//2
        P=np.fromfile(n,'<f').reshape(-1,8)[:,:3]
        a=[2.36,np.pi,-.73,.70,np.pi/2,-np.pi/2,np.pi][i]
        e=[.19,0,.20,.22,0,0,.025][i]
        R=np.array([[np.sin(a),0,-np.cos(a)],[np.cos(a)*np.sin(e),-np.cos(e),np.sin(a)*np.sin(e)]])
        q=P@R.T;mid=(q.max(0)+q.min(0))/2
        k=.944*min(np.array([w,h])/np.ptp(q,axis=0))
        def ground(x,z):
            u,v=([x,0,z]@R.T-mid)*k+[w*.5,h*.5]
            return f'{u:.2f},{v:.2f}'
        cmd=['magick','-size',f'{w}x{h}','xc:none','-fill','#29323868']
        if i in (0,2,3):
            cmd+=['-draw','polygon '+' '.join(ground(x,z) for x,z in [(-1.07,-5.27),(-1.07,5.27),(1.07,5.27),(1.07,-5.27)])]
        for z in (AX if i!=6 else []):
            for x in (-1.08,1.08):
                cmd+=['-fill','#17222ce0','-draw',f'ellipse {ground(x,z)} {k*.32:.2f},{k*.055:.2f} 0,360']
        cmd+=['-resize','25%','-blur',f'0x{k*.014:.2f}','-resize',f'{w}x{h}!', '-size',f'{w}x{h}','-depth','8','rgba:-','-compose','over','-composite','-trim','+repage','-strip','PNG32:temp.png']
        sp.run(cmd,input=raw,check=True)
    view('main',0,2352)
    sp.run(['magick','-size','1280x768','gradient:#f4f3ed-#ced8d9','(','temp.png','-resize','1200x691',')','-gravity','center','-composite','-strip','-define','png:exclude-chunks=date,time','PNG24:previewimage.png'],check=True)
    tiles=[]
    for j,(n,i) in enumerate([('main',0),('main',2),('main',1),('main',6),('main',4),('main',5),('lod1',0),('lod1',2)]):
        view(n,i,1440)
        p=f'{j}.png'
        sp.run(['magick','temp.png','-resize','738x356','-background','#e9edec','-gravity','center','-extent','764x384','-alpha','remove','-strip',p],check=True)
        tiles.append(p)
    from PIL import Image
    page=Image.new('RGB',(1536,1552),'white')
    for i,path in enumerate(tiles):
        with Image.open(path) as tile:
            page.paste(tile.convert('RGB'),(2+(i%2)*768,2+(i//2)*388))
    page.save('views.png',compress_level=6)
def run():
    for name in ('dds','look'):sp.run(['g++','-O2','-std=c++17',str(Path(__file__).with_name(name+'.cpp')),'-o',name],check=True)
    BUS.mkdir()
    settings()
    sound.audio()
    art.maps()
    for far in [False,True]:
        model.generate(far)
        obj('lod1' if far else 'main')
    previews()
    for p in ['main','lod1','look','dds','temp.png']+[str(i)+'.png' for i in range(8)]:Path(p).unlink()
if __name__=='__main__':run()
