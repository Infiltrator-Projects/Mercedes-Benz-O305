"""HAL commercial geometry. Evaluate the project dimensions and assembly
recipes from analytic surfaces. Nothing here reads a mesh, drawing or raster.
The physical axes are X across the chassis, Y up and Z forward, in metres.
"""
from design import *
from codec import save,decoded
from collections import defaultdict
from math import pi,cos,sin,sqrt,acos
import numpy as np
A=np.asarray
def norm(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1.e-16)

def grid(tex,us,vs,point,normal,uv=None,smooth=True):
    # Pick the short diagonal on curved panels, with alternating ties.
    us,vs=tuple(us),tuple(vs)
    samples=[(u,v) for v in vs for u in us]
    xyz=np.array([point(*q) for q in samples],float)
    x,y,w,h=AT[tex]
    charts=np.array([uv(*q) if uv else q for q in samples],float)
    coords=(charts*(w,h)+(x,y))/1024
    idx=np.arange(len(samples)).reshape(len(vs),len(us))
    a,b,c,d=[z.ravel() for z in (idx[:-1,:-1],idx[:-1,1:],idx[1:,1:],idx[1:,:-1])]
    ac=np.sum((xyz[a]-xyz[c])**2,axis=1)
    bd=np.sum((xyz[b]-xyz[d])**2,axis=1)
    invert=np.where(abs(ac-bd)<1e-12,(a+a//len(us))%2,bd<ac)
    quad=np.where(invert[:,None],np.column_stack((b,c,d,a)),np.column_stack((a,b,c,d)))
    faces=quad[:,[0,1,2,2,3,0]].reshape(-1,3)
    verts=xyz[faces]
    cross=np.cross(verts[:,1]-verts[:,0],verts[:,2]-verts[:,0])
    use=np.linalg.norm(cross,axis=1)>1.e-10
    faces=faces[use]
    if not len(faces):return
    unit=norm(cross[use])
    outward=normal(verts[use].mean(1)) if callable(normal) else normal
    rev=np.einsum('ij,ij->i',unit,np.broadcast_to(outward,unit.shape))<0
    faces[rev]=faces[rev,::-1]
    unit[rev]*=-1
    if smooth and len(faces)>2:
        # Angle weighting keeps the highlights stable on long thin coachwork.
        acc=np.zeros_like(xyz)
        for j in range(3):
            origin=xyz[faces[:,j]]
            s=norm(xyz[faces[:,(j+1)%3]]-origin)
            t=norm(xyz[faces[:,(j+2)%3]]-origin)
            scale=np.array([acos(v) for v in np.clip(np.sum(s*t,axis=1),-1,1)])
            np.add.at(acc,faces[:,j],unit*scale[:,None])
        for left,right in [(idx[:,0],idx[:,-1]),(idx[0],idx[-1])]:
            if np.max(abs(xyz[left]-xyz[right]))<1e-8:
                acc[left]=acc[right]=acc[left]+acc[right]
        normals=norm(acc)[faces]
        bad=np.sum(normals*unit[:,None],axis=2)<.55
        normals=np.where(bad[:,:,None],unit[:,None],normals)
    else:normals=np.broadcast_to(unit[:,None],(len(faces),3,3))
    # Discard sub-nanounit numerical noise and negative zero before export.
    normals=np.round(normals,10)+0.0
    groups[group].append((xyz[faces],coords[faces],normals))

S=(0.,1.)
def steps(k,l):return np.linspace(0,1,1+(l if far else k))
def box(p,size,tex,decals=None):
    # Inset six planar faces and close the twelve bevels and eight corners.
    # Mounting faces remain on the specified planes. Keep trim and switchgear sharp.
    p=A(p,float);h=A(size,float)*.5
    chamfer=0.
    if not far and min(h)>.032 and (max(h)>.46 or decals or tex in ('amber','rubber','red','chrome')):
        used=sum(sum(len(t[0]) for t in sub) for sub in groups.values())
        if used<3600:chamfer=min(.023,min(h)*.18)
    span=h-chamfer
    for i in range(3):
        for sign in (-1,1):
            outward=np.eye(3)[i]*sign
            u=np.eye(3)[2 if i!=2 else 0]*(-sign if i==0 else sign if i==2 else 1)
            v=np.eye(3)[0 if i==1 else 1]
            centre=p+outward*h[i]
            grid((decals or {}).get((i,sign),tex),S,S,lambda a,b:centre+span*((2*a-1)*u+(1-2*b)*v),outward,smooth=False)
    if not chamfer:return
    for i in range(3):
        for s in (-1,1):
            for t in (-1,1):
                u=np.eye(3)[(i+1)%3]*s
                v=np.eye(3)[(i+2)%3]*t
                def edge(a,b):
                    return p+(u+v+np.eye(3)[i]*(2*a-1))*span+chamfer*((1-b)*u+b*v)
                grid(tex,S,S,edge,u+v,smooth=False)
    for i in range(8):
        signs=np.array([1 if i&(1<<j) else -1 for j in range(3)])
        pts=p+span*signs+np.diag(signs*chamfer)
        grid(tex,S,S,lambda a,b:pts[2 if b else int(a)],signs,smooth=False)
def rod(a,b,r,tex='rubber',k=6,ends=False):
    a=A(a,float);b=A(b,float)
    axis=norm(b-a)
    u=norm(np.cross(axis,np.eye(3)[abs(axis).argmin()]))
    v=np.cross(axis,u)
    samples=np.linspace(0.,1.,k+1)
    def ray(t):return r*(u*cos(2*pi*t)+v*sin(2*pi*t))
    def normal(pts):
        d=pts-a
        return d-(d@axis)[:,None]*axis
    grid(tex,samples,S,lambda t,z:a+(b-a)*z+ray(t),normal)
    if ends:
        for centre,d in [(a,-axis),(b,axis)]:
            grid(tex,samples,S,lambda t,s:centre+s*ray(t),d,lambda t,s:(.5+.49*s*cos(t*2*pi),.5-.49*s*sin(t*2*pi)),False)
def roadwheel(side,z,r,x,segments,rear,inside=False,coach=False):
    # Radial section. Raised rim bead, recessed rear hub, curved sidewall,
    # front and rear tyre shoulders, and a separate inboard closing disc.
    half=.202 if coach else .211
    dish=.088 if rear else .19
    if inside:
        profile=[(0,.169),(.84,.209),(1,half)]
    elif far:
        profile=[(0,.293),(.572,.225),(.87,.27),(1,half)]
    else:
        profile=[(0,.316),(.168,.317),(.213,.288),(.265,dish+.049),
                 (.413,dish),(.486,.194),(.531,.272),(.566,.28),(.61,.245),
                 (.711,.282),(.840,.285),(.932,.269),(.98,.232),(1,half)]
    def vertex(a,d,q):
        return side*(x+r*q),r*(1+d*sin(a)),z+r*d*cos(a)
    def wheel_uv(a,d):return .5-.498*side*d*cos(a),.5-.498*d*sin(a)
    angles=np.linspace(0,2*pi,segments+1)
    grid('wheel',angles,range(len(profile)),lambda a,j:vertex(a,*profile[j]),(side,0,0),lambda a,j:wheel_uv(a,profile[j][0]))
    band=[(1,half),(1,-half)] if far or inside else [(1,half),(1,-.169),(.968,-.218)]
    grid('tread',angles,range(len(band)),lambda a,j:vertex(a,*band[j]),lambda q:(q-[0,r,z])*[0,1,1],lambda a,j:(j/(len(band)-1),a/(2*pi)))
    grid('tire',angles,S,lambda a,d:vertex(a,d*band[-1][0],band[-1][1]),(-side,0,0),wheel_uv)
    if not far and not inside and coach:
        for a in np.arange(10)*pi/5:
            y=r*(1+.31*sin(a));s=z+r*.31*cos(a)
            rod((side*(x+.102*r),y,s),(side*(x+.256*r),y,s),.014,'chrome',6,True)

def shell():
    # Side skirts end at true semicircular wheel openings. The roof curves both ways.
    def wid(y):return float(np.interp(y,[.25,.44,1.43,2.60,2.78,2.87,2.95,2.99],[1.207,1.245,1.25,1.233,1.21,1.175,1.08,.96]))
    def widthend(y):return wid(y)-.145
    def length(y,front):return float(np.interp(y,[.25,.58,1.43,2.59,2.68,2.85,2.94,2.99],
        [5.38,5.415,5.416,5.35,5.43,5.425,5.36,5.26] if front else [5.38,5.42,5.42,5.404,5.397,5.38,5.33,5.26]))
    def bow(x,y,f):return length(y,f)+(.046 if f else .021)*(1-(x/widthend(y))**2)
    ys=[.25,.64,1.43,2.59,2.68,2.85,2.94,2.99] if far else [.25,.44,.64,1.14,1.37,1.43,1.56,2.25,2.59,2.68,2.78,2.85,2.87,2.94,2.95,2.99]
    for d in (-1,1):
        tex='street' if d==1 else 'door'
        def mapSide(z,y):return (.5-d*z/11,(3-y)/2.75)
        def side(z,y):return (d*wid(y),y,z)
        def wall(zz,hh):
            grid(tex,zz,hh,side,(d,0,0),mapSide)
        wall([-5.26,-3.28,-2.04,2.32,3.56,5.26] if far else np.linspace(-5.26,5.26,14),[1.14]+[y for y in ys if y>1.14])
        for a,b in [(-5.26,-3.28),(-2.04,2.32),(3.56,5.26)]:
            wall([a,b],[.25,.44,1.14])
        for z in AX:
            def arch(t,r=.62):return z+r*cos(t),.515+r*sin(t)
            arc=steps(22,10)*pi
            def point(t,v):
                x,h=arch(t);return x,h+(1.14-h)*v
            grid(tex,arc,S,lambda t,v:side(*point(t,v)),(d,0,0),lambda t,v:mapSide(*point(t,v)))
            # Dark inner tub and bevelled rolled lip
            path=[(z+.62,.25)]+[arch(t) for t in arc]+[(z-.62,.25)]
            I=range(len(path))
            grid('black',I,S,lambda j,v:(d*(wid(path[j][1])*(1-v)+.62*v),path[j][1],path[j][0]),lambda p:([0,.515,z]-p)*[0,1,1],lambda j,v:(j/(len(path)-1),v))
            grid('iron',[z-.62,z+.62],[.25,1.14],lambda a,b:(d*.62,b,a),(d,0,0),lambda a,b:((a-z+.62)/1.24,b-.25))
            if not far:
                grid('rubber',arc,S,lambda t,v:(d*1.254,.515+(.62+v*.025)*sin(t),z+(.62+v*.025)*cos(t)),(d,0,0),lambda t,v:(t/pi,v))
                box((d*.962,.328,z-.65),(.48,.29,.036),'rubber')
        if not far:
            for a,b in ([(.2,10.78)] if d==1 else [(1.56,6.23),(7.52,10.78)]):
                for y in [1.45,2.625]:
                    box((d*wid(y),y,5.5-(a+b)/2),(.02,.016,b-a),'chrome')
            for a,b in (LEFT if d==1 else GLASS):
                box((d*1.246,2.312,5.5-(a+b)*.5),(.018,.019,b-a-.05),'iron')
            if d==-1:
                for a,b in DOORS:
                    for q in (a,(a+b)*.5,b):box((-1.249,1.5,5.5-q),(.016,2.18,.023),'rubber')
                    box((-1.246,.286,5.5-(a+b)*.5),(.068,.059,b-a),'steel')
            for z in (5.24,1.94,-.47,-4.94):box((d*1.249,.763,z),(.026,.043,.081),'amber')
        # narrow rounded corner columns mapped to the end artwork
        for f in [True,False]:
            e=1 if f else -1
            def turn(t,y):return d*(widthend(y)+.145*sin(pi*t/2)),y,e*(5.26+(length(y,f)-5.26)*cos(pi*t/2))
            grid('front' if f else 'rear',steps(5,2),ys,turn,(d,0,e),lambda t,y:(.5+e*turn(t,y)[0]/2.5,(3-y)/2.75))
    for f in [True,False]:
        e=1 if f else -1
        grid('front' if f else 'rear',steps(10,4),ys,lambda t,y:(widthend(y)*(2*t-1),y,e*bow(widthend(y)*(2*t-1),y,f)),(0,0,e),lambda t,y:(.5+e*widthend(y)*(2*t-1)/2.5,(3-y)/2.75))
    grid('roof',steps(9,3),steps(6,4),lambda u,v:((1-2*v)*.96,2.99+.025*sin(pi*v)*sin(pi*u),(1-2*u)*5.26),(0,1,0))
    for z in AX:
        rod((-.805 if z<0 else -.982,.505,z),(.805 if z<0 else .982,.505,z),.076,'iron',6 if far else 14)
        if not far:
            for d in (-1,1):
                box((d*.526,.392,z),(.112,.09,1.29),'tire')
    box((0,.56,0),(1.22,.50,10.54),'iron')
    for a,b in [(-5.26,-3.28),(-2.04,2.32),(3.56,5.26)]:
        grid('iron',S,S,lambda u,v:((u-.5)*2.414,.25,a+v*(b-a)),(0,-1,0))
    for e in (-1,1):
        # close the crown between the curved header and the roof
        for d in (-1,1):
            grid('ivory',steps(5,2),S,lambda t,v:(d*(.815*t),2.99,e*(5.26+(.046 if e==1 else .021)*(1-t*t)*v)), (0,1,0))
        grid('iron',S,S,lambda u,v:((u-.5)*2.10,.25,e*(5.26+v*.13)),(0,-1,0))

def fittings():
    for e in (-1,1):
        box((0,.446,e*5.429),(2.35,.327,.142),'rubber')
        for d in (-1,1):
            box((d*1.18,.446,e*5.35),(.10,.327,.23),'rubber')
        box((.47 if e==1 else 0,.454 if e==1 else .884,e*(5.50 if e==1 else 5.45)),(.503,.131,.025),'iron',{(2,e):'plate'})
    box((0,2.799,5.45),(1.63,.276,.064),'rubber',{(2,1):'sign'})
    for d in (-1,1):
        x=.99*d
        rod((x,.90,5.40),(x,.90,5.47),.121,'chrome',10 if far else 24)
        rod((x,.90,5.469),(x,.90,5.482),.105,'head',10 if far else 24,True)
        box((d*1.089,.935,-5.425),(.136,.433,.064),'rubber')
        for y,c in [(.787,'white'),(.885,'red'),(.985,'red'),(1.085,'amber')]:
            box((d*1.089,y,-5.46),(.106,.086,.012),c)
        if not far:
            rod((d*.964,.46,5.498),(d*.964,.46,5.512),.073,'head',16,True)
            box((1.193*d,1.332,5.345),(.072,.154,.065),'amber')
            # wing mirrors, curved support bracket and windscreen arms
            rod((1.195*d,2.52,5.21),(1.42*d,2.51,5.32),.021,'rubber',8)
            rod((1.42*d,2.51,5.32),(1.42*d,2.214,5.305),.015,'rubber',8)
            box((1.421*d,2.21,5.30),(.163,.332,.074),'rubber',{(2,-1):'mirror'})
            rod((.34*d,1.453,5.477),(.686*d,1.875,5.455),.016,'rubber')
            rod((.437*d,1.553,5.48),(.954*d,2.243,5.435),.018,'rubber')
            rod((.893*d,2.155,5.441),(.951*d,2.23,5.437),.01,'iron')
            box((d*.86,2.968,5.285),(.146,.032,.062),'white')
            for j in range(7):
                box((d*.535,1.332-j*.03,-5.449),(.82,.01,.024),'ruby')
    box((0,2.021,5.431),(.035,1.146,.076),'rubber')
    for z in [-3.97,-.78,2.9]:
        box((0,3.018,z),(1.28,.046,.723),'steel')
        box((0,3.056,z),(1.244,.049,.682),'ivory')
        if not far:
            for i in range(7):box((0,3.085,z-.20+i*.064),(.95,.014,.026),'steel')
    if not far:
        for x in [-.54,.54]:box((x,.271,0),(.084,.15,9.57),'iron')
        rod((.742,.256,-4.15),(.742,.256,-5.485),.051,'steel',12)
        rod((.742,.256,-5.48),(.742,.256,-5.489),.041,'black',12,True)
        for y in [1.322,1.29,1.258,1.226,1.194]:box((0,y,5.464),(.60,.018,.024),'ruby')
    # Front roundel constructed with three tapered strokes and a circular rim.
    def badge(t,r):return r*sin(t),.94+r*cos(t),5.478
    grid('chrome',2*pi*steps(36,12),[.119,.132],badge,(0,0,1),lambda t,r:(t/(2*pi),(r-.119)/.013))
    for a in [0,2*pi/3,4*pi/3]:
        grid('chrome',S,S,lambda u,v:(v*.124*sin(a)+(u-.5)*(.042-.038*v)*cos(a),.94+v*.124*cos(a)-(u-.5)*(.042-.038*v)*sin(a),5.479),(0,0,1))

def wheels():
    global group
    for i,z in enumerate(AX):
        group=f'tire{i+1}Shape'
        for side in (-1,1):
            for inner in range(i+1):
                roadwheel(side,z,.505,1.083-.297*inner,12 if far else 24,i>0,inner>0,True)
    group='body'


def generate(distant):
    global group,far,groups
    group='body';groups=defaultdict(list);far=distant
    shell();fittings();wheels()
    name='lod1' if far else 'main'
    from refit import refit
    refit(BUS.name,name,groups)
    items=[(key,*[np.concatenate(a) for a in zip(*lst)],0) for key,lst in groups.items()]
    path=BUS/(name+'.nmf')
    print(name,[(i[0],len(i[1])) for i in items],save(path,[MAT],items))
    decoded(path,True)
