"""Digitize Guo et al. Fig. 2 from page 3 rendered with pdftoppm -scale-to 1900."""

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

HERE = Path(__file__).resolve().parent

EXPERIMENT_PHASE = {
    'bistable': [[10,20],[10,30],[20,40],[30,50],[40,50],[50,60],
                 [60,60],[70,60],[80,60],[80,50],[90,50]],
    'monostable': [[10,40],[20,50],[30,60],[40,60],[50,70],[60,70],[70,70],[80,70],[90,60]],
}
# Centers of the blue triangle markers, read visually.
BLUE_E = [[1193,815],[1208,772],[1218,680],[1222,665],[1228,687],
          [1231,710],[1234,741],[1236,757],[1238,775]]
BLUE_F = [[1193,1061],[1208,1058],[1213,1052],[1215,1036],[1216,1045],[1216,1055]]
# Marker centers and hatched bar tops in the original page raster.
PEAK_Y = {'FEA center':1242,'Exp center':1255,
          'FEA HES':[1242,1232,1227,1227,1233,1242],
          'FEA LES':[1240,1259,1278,1301,1327,1357],
          'Exp HES':[1237,1230,1234,1238,1231,1259],
          'Exp LES':[1238,1255,1277,1306,1332,1360]}
STROKE_Y = {'FEA center':1162,'Exp center':1183,
            'FEA HES':[1286,1275,1264,1251,1242,1243],
            'FEA LES':[1286,1300,1311,1327,1342,1355],
            'Exp HES':[1285,1267,1265,1265,1244,1261],
            'Exp LES':[1285,1317,1322,1326,1340,1360]}
# Color beam region and the left and right clamp centers in the enlarged crop.
SHAPES = [
    ((147,163,483,371),(154,172),(478,172)),
    ((629,142,1043,385),(633,245),(1037,244)),
    ((1234,145,1631,374),(1237,242),(1626,242)),
    ((139,664,456,960),(145,674),(450,930)),
    ((666,663,996,957),(672,675),(989,941)),
    ((1237,682,1556,956),(1241,689),(1549,947)),
]


def trace_shape(im, box, start, end):
    x0, y0, _, _ = box
    rgb = np.asarray(im.crop(box)).astype(int)
    distance = distance_transform_edt(rgb.max(axis=2)-rgb.min(axis=2)>25)
    weights = 1 + 3/(.3+distance)
    nodes = np.arange(distance.size).reshape(distance.shape)
    edges, values = [], []
    for a,b,norm in [(np.s_[:,:-1],np.s_[:,1:],1),
                     (np.s_[:-1,:],np.s_[1:,:],1),
                     (np.s_[:-1,:-1],np.s_[1:,1:],np.sqrt(2)),
                     (np.s_[:-1,1:],np.s_[1:,:-1],np.sqrt(2))]:
        edges.append(np.c_[nodes[a].ravel(),nodes[b].ravel()])
        values.append(((weights[a]+weights[b])*norm/2).ravel())
    src, dst = np.concatenate(edges).T
    graph = csr_matrix((np.concatenate(values),(src,dst)),shape=(distance.size,distance.size))
    i0 = nodes[start[1]-y0,start[0]-x0]
    i1 = nodes[end[1]-y0,end[0]-x0]
    _, pre = dijkstra(graph,directed=False,indices=i0,return_predecessors=True)
    order = [i1]
    while order[-1] != i0:
        order.append(pre[order[-1]])
    y, x = np.array(np.unravel_index(order[::-1],distance.shape),float)
    px = 60/(end[0]-start[0])
    xy = np.c_[(x+x0-start[0])*px,(start[1]-y-y0)*px]
    s = np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    return np.column_stack([np.interp(np.linspace(0,s[-1],101),s,p) for p in xy.T]).tolist()


def digitize(path):
    im = Image.open(path).convert('RGB')
    r,g,b = np.asarray(im,dtype=int).transpose(2,0,1)
    purple = ((r-g>12)&(b-g>2)&(r<185)&(g<140))
    red = (r-g>60)&(g<125)&(b<135)
    xs = np.arange(690,988,15)
    ys = [223+np.median(np.flatnonzero(purple[223:414,x])) for x in xs]

    def red_points(x0, x1, yl, yr):
        return [(x,yl+np.median(y)) for x in range(x0,x1)
                if (y:=np.flatnonzero(red[yl:yr,x])).size]

    def force_curve(points, x0, y0, force_scale):
        return [[(x-x0)*20/53,(y0-y)*.6/force_scale] for x,y in points]

    crop = im.crop((159,615,993,1110)).resize((1668,990))
    return {
        'phase_experiment': EXPERIMENT_PHASE,
        'phase_theory': np.c_[(990-xs)*100/302,(np.array(ys)-224)*100/282].tolist(),
        'force_peak_G': {k:((1382-np.asarray(v))*.6/147).tolist() for k,v in PEAK_Y.items()},
        'stroke_H': {k:((1382-np.asarray(v))*.15).tolist() for k,v in STROKE_Y.items()},
        'red_E': force_curve(red_points(1198,1238,657,816),1198,815,159),
        'blue_E': force_curve(BLUE_E,1198,815,159),
        'red_F': force_curve(red_points(1076,1133,909,1062),1076,1061,157),
        'blue_F': force_curve(BLUE_F,1207,1061,157),
        'contact_zero_x_px': {'symmetric':1198,'offset_left':1207,'offset_right':1076},
        'max_stress_MPa': [455,844,844,323,355,648],
        'centerlines_D_mm': [trace_shape(crop,*args) for args in SHAPES],
    }


if __name__ == '__main__':
    (HERE/'fig2_readings.json').write_text(json.dumps(digitize(sys.argv[1]),indent=2)+'\n')
