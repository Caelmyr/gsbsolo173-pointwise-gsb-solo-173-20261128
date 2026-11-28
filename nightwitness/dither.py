"""Original detector-pixel readings for a supplied camera offset."""
import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame
from .cover import share,summaries
from .spatial import image_points,read_polygon
from .values import InputError, integer, rounded, sequence, value_range


PURPOSES = (
    ("sky", "Sky candidate", ("sky", "sky candidate", "candidate", "same sky", "same-sky")),
    ("detector", "Detector suspect", ("detector", "detector suspect", "suspect", "fixed detector", "same detector")),
)
PURPOSE_KEYS = ("purpose", "mark_purpose", "use", "use_case", "intent", "category")


def purpose_of(params,default="sky"):
    """Return the canonical mark purpose and its display label."""
    chosen=None
    for key in PURPOSE_KEYS:
        if params.get(key) not in (None,""):
            chosen=params.get(key)
            break
    if chosen in (None,""):
        chosen=default
    if not isinstance(chosen,str):
        raise InputError("Choose whether this mark is a sky candidate or a detector suspect.")
    token=" ".join(chosen.strip().lower().replace("_"," ").replace("-"," ").split())
    for key,label,aliases in PURPOSES:
        if token==key or token==label.lower() or token in aliases:
            return key,label
    raise InputError("Choose whether this mark is a sky candidate or a detector suspect.")


def raw_reading(light,valid,point):
    x,y=point
    height,width=light.shape
    if 0<=x<width and 0<=y<height and valid[y,x]:
        return float(light[y,x])
    return None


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
            "luminance":rounded(light[y,x],9) if native else None,
            "raw_luminance":float(light[y,x]) if native else None,
            "above_limit":bool(light[y,x]>=level) if native else None}


def shown(value):
    return format(float(value),".9g")


def measurements(scope,light,valid,threshold):
    native=scope&valid
    found=native&(light>=threshold)
    count=int(native.sum())
    return {"expected_witness_pixels":int(scope.sum()),"observed_witness_pixels":count,
            "bright_original_pixels":int(found.sum()),"native_coverage":share(count,scope.sum()),
            "mean_window_luminance":rounded(light[native].mean(),6) if count else None}


def ledger_decision(purpose,purpose_label,observed,point,level,frame_name):
    """A ledger mark is only valid when its original point is measured and bright enough."""
    if observed is None:
        return {"usable":False,"role":purpose,"outcome":"no record",
                "reason":"No %s can be recorded: the original point at %d, %d in %s has no measured value." % (
                    purpose_label.lower(),point[0],point[1],frame_name)}
    if observed<level:
        return {"usable":False,"role":purpose,"outcome":"no record",
                "reason":"No %s can be recorded: the original point at %d, %d in %s measured %s, below the %s original limit." % (
                    purpose_label.lower(),point[0],point[1],frame_name,shown(observed),shown(level))}
    return {"usable":True,"role":purpose,"outcome":"mark recorded",
            "reason":"Recorded a %s at the original point %d, %d in %s: measured %s, at or above the %s original limit." % (
                purpose_label.lower(),point[0],point[1],frame_name,shown(observed),shown(level))}


def sky_ledger(frame,params):
    point=marker(frame,params)
    dx,dy,radius,level=controls(params)
    purpose,purpose_label=purpose_of(params)
    light,valid=luminance_from_frame(frame)
    region=local_window(frame.shape,point,radius)
    actual=region&valid
    hit=point_report(light,valid,point,"source mark",level)
    observed=raw_reading(light,valid,point)
    decision=ledger_decision(purpose,purpose_label,observed,point,level,frame.metadata.name)
    if not decision["usable"]:
        raise InputError(decision["reason"])
    return {
        "title":"Sky mark ledger","annotation":[point],"statistics":measurements(region,light,valid,level),
        "native_sites":[hit],
        "mark":{"purpose":purpose,"purpose_label":purpose_label,"source_xy":point,
                "brightness_minimum":level,"source_luminance":rounded(observed,9)},
        "guidance":{"grid":list(frame.shape),"orientation":frame.metadata.orientation,
                    "scale_mm":frame.metadata.mm_per_pixel,"points":[point],"dither_x":dx,"dither_y":dy,
                    "radius_px":radius,"brightness_minimum":level,"purpose":purpose},
        "decision":decision,
        "legend":"Save one measured original detector location, its intended use and the supplied displacement for the next exposure.",
    },{"main":np.where(actual,light,np.nan),"support":actual,
       "selection":actual&(light>=level),"uncertain":region&~valid}


def purpose_decision(purpose,original,fixed,scene,level,current_name,source_name,anchor,shifted):
    """Decide whether this repeat leaves a usable record for the saved purpose."""
    original_ok=original["native"] and original["above_limit"]
    fixed_ok=fixed["native"] and fixed["above_limit"]
    scene_ok=scene["native"] and scene["above_limit"]
    where="%s at original detector %d, %d" % (current_name,anchor[0],anchor[1])
    sky_where="%s at same-sky detector %d, %d" % (current_name,shifted[0],shifted[1])
    if original_ok:
        anchor_note="the original mark measured %s in %s at %d, %d, at or above the %s limit" % (
            shown(original["raw_luminance"]),source_name,anchor[0],anchor[1],shown(level))
    elif not original["native"]:
        anchor_note="the original mark in %s at %d, %d has no measured value" % (source_name,anchor[0],anchor[1])
    else:
        anchor_note="the original mark measured %s in %s at %d, %d, below the %s limit" % (
            shown(original["raw_luminance"]),source_name,anchor[0],anchor[1],shown(level))
    if purpose=="sky":
        if scene_ok and original_ok:
            suffix="same sky point measured %s, at or above the limit" % shown(scene["raw_luminance"])
            if fixed_ok:
                suffix+="; fixed detector point also measured %s" % shown(fixed["raw_luminance"])
            return {"usable":True,"role":purpose,"outcome":"sky candidate",
                    "reason":"Keep a same-sky candidate from %s: %s; %s." % (sky_where,anchor_note,suffix)}
        if not scene["native"]:
            detail="the same sky point at %d, %d in %s has no measured value" % (shifted[0],shifted[1],current_name)
        elif not scene_ok:
            detail="the same sky point at %d, %d measured %s, below the %s limit" % (
                shifted[0],shifted[1],shown(scene["raw_luminance"]),shown(level))
        else:
            detail="the same sky point measured %s, at or above the limit, but the original mark is not usable" % shown(scene["raw_luminance"])
        return {"usable":False,"role":purpose,"outcome":"no record",
                "reason":"No same-sky candidate from %s: %s; %s." % (where,anchor_note,detail)}
    if fixed_ok and scene["native"] and not scene["above_limit"] and original_ok:
        return {"usable":True,"role":purpose,"outcome":"detector suspect",
                "reason":"Flag the fixed detector point from %s: %s; the fixed detector point measured %s, at or above the limit; "
                         "the same sky point at %d, %d measured %s, below the limit." % (
                             where,anchor_note,shown(fixed["raw_luminance"]),shifted[0],shifted[1],shown(scene["raw_luminance"]))}
    if not fixed["native"]:
        detail="the fixed detector point at %d, %d in %s has no measured value" % (anchor[0],anchor[1],current_name)
    elif not fixed_ok:
        detail="the fixed detector point at %d, %d measured %s, below the %s limit" % (
            anchor[0],anchor[1],shown(fixed["raw_luminance"]),shown(level))
    elif not scene["native"]:
        detail="the same sky point at %d, %d in %s has no measured value" % (shifted[0],shifted[1],current_name)
    elif scene_ok:
        detail="the same sky point at %d, %d also measured %s, at or above the limit" % (
            shifted[0],shifted[1],shown(scene["raw_luminance"]))
    else:
        detail="the fixed detector point measured %s and the same sky point measured %s, below the limit, but the original mark is not usable" % (
            shown(fixed["raw_luminance"]),shown(scene["raw_luminance"]))
    return {"usable":False,"role":purpose,"outcome":"no record",
            "reason":"No detector suspect from %s: %s; %s." % (where,anchor_note,detail)}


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
    purpose,purpose_label=purpose_of(settings)
    shifted=[anchor[0]+dx,anchor[1]+dy]
    old,old_valid=luminance_from_frame(source)
    light,valid=luminance_from_frame(current)
    original=point_report(old,old_valid,anchor,"source mark",level)
    fixed=point_report(light,valid,anchor,"same detector",level)
    scene=point_report(light,valid,shifted,"same sky",level)
    region=local_window(current.shape,anchor,radius)|local_window(current.shape,shifted,radius)
    present=region&valid
    decision=purpose_decision(purpose,original,fixed,scene,level,current.metadata.name,
                              source.metadata.name,anchor,shifted)
    return {
        "title":"Dither comparison","annotation":[anchor,shifted],
        "statistics":measurements(region,light,valid,level),
        "native_sites":[original,fixed,scene],
        "dither":{"source_xy":anchor,"detector_xy":anchor,"sky_xy":shifted,"offset_xy":[dx,dy],
                  "brightness_minimum":level,"witness_radius":radius,
                  "purpose":purpose,"purpose_label":purpose_label},
        "decision":decision,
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
