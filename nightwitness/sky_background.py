"""Native sky and detector-background readings in fixed observed regions."""
import numpy as np

from .colour import luminance_from_frame, rgb_lab
from .cover import share
from .dither import same_detector
from .spatial import read_polygon,rectangle
from .values import InputError, integer, rounded, sequence, value_range


def patch_bounds(frame,params):
    h,w=frame.shape
    points=params.get("points") or [[w*.21,h*.27],[w*.60,h*.47]]
    ys,xs=rectangle(points,frame.shape)
    return [int(xs.start),int(ys.start),int(xs.stop)-1,int(ys.stop)-1]


def original_patch(shape,bounds):
    x0,y0,x1,y1=bounds
    wanted=np.zeros(shape,dtype=bool)
    wanted[y0:y1+1,x0:x1+1]=True
    return wanted,[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]


def background_limit(params):
    return value_range(params.get("background_maximum",.27),"Original background ceiling",.001,.95)


def patch_statistics(light,valid,region,ceiling):
    measured=region&valid
    sample=light[measured]
    seen=len(sample)
    mid=float(np.median(sample)) if seen else None
    return {"expected_background_pixels":int(region.sum()),"native_background_pixels":seen,
            "coverage":share(seen,region.sum()),"above_background_limit":int(np.count_nonzero(sample>ceiling)),
            "median_light":rounded(mid,6) if seen else None,
            "median_absolute_deviation":rounded(np.median(np.abs(sample-mid)),6) if seen else None}


def read_background(frame,params,bounds,title,with_guide=False):
    region,outline=original_patch(frame.shape,bounds)
    light,valid=luminance_from_frame(frame)
    measured=region&valid
    ceiling=background_limit(params)
    report={"title":title,"annotation":outline,
            "statistics":patch_statistics(light,valid,region,ceiling),
            "legend":"Read original sky and background light without adjusting the detector codes."}
    if with_guide:
        report["guidance"]={"grid":list(frame.shape),"orientation":frame.metadata.orientation,
                           "scale_mm":frame.metadata.mm_per_pixel,"bounds_xyxy":bounds,"background_maximum":ceiling}
    return report,{"main":np.where(measured,light,np.nan),"support":measured,
                   "selection":measured&(light>ceiling),"uncertain":region&~valid}


def background_ledger(frame,params):
    return read_background(frame,params,patch_bounds(frame,params),"Sky background ledger",True)


def background_repeat(frame,params):
    saved=params.get("background_finding")
    if saved is None:
        return read_background(frame,params,patch_bounds(frame,params),"Sky background repeat")
    if saved.get("grid")!=list(frame.shape) or saved.get("orientation")!=frame.metadata.orientation:
        raise InputError("Use the detector grid used to save the background patch.")
    h,w=frame.shape
    a,b,c,d=sequence(saved.get("bounds_xyxy"),"Saved background window",4,4)
    x0=integer(a,"Left",0,w-1)
    y0=integer(b,"Top",0,h-1)
    bounds=[x0,y0,integer(c,"Right",x0,w-1),integer(d,"Bottom",y0,h-1)]
    return read_background(frame,saved,bounds,"Sky background repeat")


def background_bands(frame,params):
    bounds=patch_bounds(frame,params)
    scope,outline=original_patch(frame.shape,bounds)
    light,valid=luminance_from_frame(frame)
    ceiling=background_limit(params)
    x0,y0,x1,y1=bounds
    stride=integer(params.get("row_band_px",12),"Native sky band height",1,120)
    rows=[]
    for start in range(y0,y1+1,stride):
        stop=min(y1+1,start+stride)
        part=np.s_[start:stop,x0:x1+1]
        rows.append({"first_row":start,"last_row":stop-1,
            **patch_statistics(light[part],valid[part],scope[part],ceiling)})
    native=scope&valid
    return {
        "title":"Night background bands","annotation":outline,
        "statistics":{"original_bands":len(rows),"observed_background_pixels":int(native.sum())},
        "bands":rows,"legend":"Reports the recorded background distribution by detector row bands.",
    },{"main":np.where(native,light,np.nan),"support":native,"selection":native&(light>ceiling)}


def sky_colour_cells(frame,params):
    outline,scope=read_polygon(params.get("points"),frame.shape)
    actual=scope&frame.valid
    colors=rgb_lab(frame.rgb)
    width=integer(params.get("cell_px",14),"Native colour cell width",3,100)
    field=np.full(frame.shape,np.nan)
    cells=[]
    for y in range(0,frame.shape[0],width):
        for x in range(0,frame.shape[1],width):
            patch=np.s_[y:y+width,x:x+width]
            keep=actual[patch]
            samples=colors[patch][keep]
            if not len(samples):
                continue
            m=np.median(samples,axis=0)
            field[patch][keep]=m[0]
            cells.append({"x":x,"y":y,"native_pixels":len(samples),"L":rounded(m[0],6),
                          "a":rounded(m[1],6),"b":rounded(m[2],6)})
    return {
        "title":"Night image colour cells","annotation":outline.tolist(),
        "statistics":{"native_cells":len(cells),"native_pixels":int(actual.sum())},
        "cells":cells,"legend":"Shows recorded apparent Lab colour in detector-aligned cells.",
    },{"main":field,"support":actual,"selection":actual}


def paired_background(first,second,params):
    same_detector(first,second)
    outline,scope=read_polygon(params.get("points"),first.shape)
    a,va=luminance_from_frame(first)
    b,vb=luminance_from_frame(second)
    joint=scope&va&vb
    diff=np.where(joint,b-a,np.nan)
    limit=value_range(params.get("maximum_background_change",.09),"Detectable recorded background change",.001,1.)
    vals=diff[joint]
    return {
        "title":"Paired native sky background","annotation":outline.tolist(),
        "statistics":{"common_original_pixels":int(joint.sum()),"common_coverage":share(joint.sum(),scope.sum()),
                      "mean_signed_change":rounded(vals.mean(),6) if len(vals) else None,
                      "above_change_limit":int(np.count_nonzero(np.abs(vals)>=limit))},
        "legend":"Reports differences where an original detector value exists in both exposures.",
    },{"main":diff,"support":joint,"selection":joint&(np.abs(diff)>=limit),"uncertain":scope&~joint}
