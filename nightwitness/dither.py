"""Original detector-pixel readings for a supplied camera offset."""
import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame
from .cover import share,summaries
from .spatial import image_points,read_polygon
from .values import InputError, integer, rounded, sequence, value_range


def same_detector(current,source):
    if current.shape!=source.shape or current.metadata.orientation!=source.metadata.orientation:
        raise InputError("Choose the same detector grid and orientation.")
    if abs(current.metadata.mm_per_pixel/source.metadata.mm_per_pixel-1)>.005:
        raise InputError("Both recorded images must have the same detector spacing.")


def marker(frame,params):
    h,w=frame.shape
    values=params.get("points")
    if values is None and ("x" in params or "y" in params):
        values=[[params.get("x"),params.get("y")]]
    points=image_points(values if values is not None else [[w*.42,h*.44]],frame.shape,"Recorded bright mark",1,1)
    return np.rint(points[0]).astype(int).tolist()


def controls(params):
    dx=integer(params.get("dither_x",5),"Known sky displacement in detector columns",-100,100)
    dy=integer(params.get("dither_y",0),"Known sky displacement in detector rows",-100,100)
    size=integer(params.get("radius_px",2),"Reading window radius",1,40)
    level=value_range(params.get("brightness_minimum",.6),"Original bright-point limit",.01,.98)
    return dx,dy,size,level


def local_window(shape,point,radius):
    x,y=point
    height,width=shape
    keep=np.zeros(shape,dtype=bool)
    if 0<=x<width and 0<=y<height:
        keep[max(0,y-radius):min(height,y+radius+1),max(0,x-radius):min(width,x+radius+1)]=True
    return keep


def point_report(light,valid,point,role,level):
    x,y=point
    height,width=light.shape
    inside=0<=x<width and 0<=y<height
    native=bool(inside and valid[y,x])
    return {"role":role,"x":x,"y":y,"in_detector":inside,"native":native,
            "luminance":rounded(light[y,x],6) if native else None,
            "above_limit":bool(light[y,x]>=level) if native else None}


def measurements(scope,light,valid,threshold):
    native=scope&valid
    found=native&(light>=threshold)
    count=int(native.sum())
    return {"expected_witness_pixels":int(scope.sum()),"observed_witness_pixels":count,
            "bright_original_pixels":int(found.sum()),"native_coverage":share(count,scope.sum()),
            "mean_window_luminance":rounded(light[native].mean(),6) if count else None}


def sky_ledger(frame,params):
    point=marker(frame,params)
    dx,dy,radius,level=controls(params)
    light,valid=luminance_from_frame(frame)
    region=local_window(frame.shape,point,radius)
    actual=region&valid
    hit=point_report(light,valid,point,"source mark",level)
    return {
        "title":"Sky mark ledger","annotation":[point],"statistics":measurements(region,light,valid,level),
        "native_sites":[hit],
        "guidance":{"grid":list(frame.shape),"orientation":frame.metadata.orientation,
                    "scale_mm":frame.metadata.mm_per_pixel,"points":[point],"dither_x":dx,"dither_y":dy,
                    "radius_px":radius,"brightness_minimum":level},
        "legend":"Save one original detector location and the supplied displacement for the next exposure.",
    },{"main":np.where(actual,light,np.nan),"support":actual,
       "selection":actual&(light>=level),"uncertain":region&~valid}


def repeat_mark(current,source,params):
    same_detector(current,source)
    settings=params.get("sky_finding")
    if settings is None:
        settings=params
    else:
        shape=sequence(settings.get("grid"),"Saved detector grid",2,2)
        if shape!=list(source.shape) or settings.get("orientation")!=source.metadata.orientation:
            raise InputError("Choose the source exposure that originally recorded this detector point.")
    anchor=marker(source,settings)
    dx,dy,radius,level=controls(settings)
    shifted=[anchor[0]+dx,anchor[1]+dy]
    old,old_valid=luminance_from_frame(source)
    light,valid=luminance_from_frame(current)
    original=point_report(old,old_valid,anchor,"source mark",level)
    fixed=point_report(light,valid,anchor,"same detector",level)
    scene=point_report(light,valid,shifted,"same sky",level)
    region=local_window(current.shape,anchor,radius)|local_window(current.shape,shifted,radius)
    present=region&valid
    return {
        "title":"Dither comparison","annotation":[anchor,shifted],
        "statistics":measurements(region,light,valid,level),
        "native_sites":[original,fixed,scene],
        "dither":{"source_xy":anchor,"detector_xy":anchor,"sky_xy":shifted,"offset_xy":[dx,dy],
                  "brightness_minimum":level,"witness_radius":radius},
        "legend":"Displays the supplied displacement, the unshifted detector site and the same sky site.",
    },{"main":np.where(present,light,np.nan),"support":present,
       "selection":present&(light>=level),"uncertain":region&~valid}


def bright_groups(frame,params):
    outline,scope=read_polygon(params.get("points"),frame.shape)
    light,valid=luminance_from_frame(frame)
    observed=scope&valid
    threshold=controls(params)[3]
    above=observed&(light>=threshold)
    components,count=label(above)
    size=integer(params.get("minimum_pixels",1),"Smallest listed bright group",1,15000)
    rows=summaries(components,light,frame.metadata.mm_per_pixel,size,100)
    selected=np.isin(components,[row["patch"] for row in rows])
    return {
        "title":"Native bright islands","annotation":outline.tolist(),
        "statistics":{"original_bright_pixels":int(above.sum()),"total_islands":count,"listed_islands":len(rows)},
        "components":rows,"legend":"Lists original bright detector groups without interpolating missing values.",
    },{"main":np.where(observed,light,np.nan),"support":observed,"selection":selected,"uncertain":scope&~valid}


def detector_row(frame,params):
    h,w=frame.shape
    ranges=params.get("points") or [[w*.21,h*.55],[w*.75,h*.55]]
    a,b=np.rint(image_points(ranges,frame.shape,"Original horizontal detector line",2,2)).astype(int).tolist()
    if a[1]!=b[1] or a[0]==b[0]:
        raise InputError("Mark two positions on one detector row.")
    start,stop=sorted((a[0],b[0]))
    y=a[1]
    light,valid=luminance_from_frame(frame)
    scope=np.zeros(frame.shape,dtype=bool)
    scope[y,start:stop+1]=True
    observed=scope&valid
    return {
        "title":"Night detector row","annotation":[[start,y],[stop,y]],
        "statistics":{"requested_positions":stop-start+1,"native_positions":int(observed.sum()),
                      "coverage":share(observed.sum(),scope.sum())},
        "profile":{"original_column":list(range(start,stop+1)),
                   "luminance":[rounded(light[y,x],6) if valid[y,x] else None for x in range(start,stop+1)]},
        "legend":"Reports actual available detector samples across the selected row.",
    },{"main":np.where(observed,light,np.nan),"support":observed,"path":observed}
