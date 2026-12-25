"""Metric O 305 layout."""
from pathlib import Path
ID='900000305'
KEY='bm305_o305_city_bus'
BUS=Path(KEY)
MAT='O305_Stadt'
AX=(2.94,-2.66)
# metres from the front edge, door side and driver side
DOORS=[(.27,1.56),(6.23,7.52)]
GLASS=[(1.60,3.10),(3.14,4.62),(4.66,6.19),(7.56,9.10),(9.14,10.78)]
LEFT=[(.20,1.63),(1.67,3.12),(3.16,4.65),(4.69,6.19),(6.23,7.72),(7.76,9.25),(9.29,10.78)]
# UV rectangles in units of 4 master pixels
AT={'street':(12,10,1000,250),'door':(12,272,1000,250),
    'front':(10,535,250,275),'rear':(272,535,250,275),
    'wheel':(532,535,174,174),'tread':(716,535,48,174),'head':(774,535,98,98),
    'roof':(12,823,1000,190),'sign':(535,722,298,52),'plate':(780,647,136,34)}
for i,m in enumerate(['tire','iron','chrome','ivory','ruby','rubber','red','amber','mirror','white','black','steel']):
    AT[m]=(537+i*39,785,28,24)
