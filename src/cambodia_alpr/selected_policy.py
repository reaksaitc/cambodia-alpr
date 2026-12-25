"""Bounded geometry preference with usable-center fallback, no labels or OCR."""
import math,time
from cambodia_alpr.support import load,OLD_RULE,STRICT
CENTER=load('soft_selection_frozen_center',OLD_RULE)
GEOMETRY=load('soft_selection_frozen_geometry',STRICT)

def choose(boxes,scores,probe,mode,limit=3):
    if mode not in ['center_retry','prefer_full'] or limit!=3 or len(boxes)!=len(scores):raise ValueError('Invalid frozen selection settings')
    if not boxes:return None,None,[],[],None
    if not all(math.isfinite(float(s)) for s in scores):raise ValueError('Nonfinite confidence')
    order=sorted(range(len(boxes)),key=lambda i:(-float(scores[i]),i));first_payload=None;fallback=None;attempts=[]
    for index in order[:limit]:
        box=boxes[index]
        if len(box)!=4 or not all(math.isfinite(float(v)) for v in box) or box[2]<=box[0] or box[3]<=box[1]:
            attempts.append({'vehicle_index':index,'center_eligible':[],'full_eligible':[],'reason':'invalid_vehicle_geometry'});continue
        payload,center,full=probe(index)
        if not set(full).issubset(center):raise ValueError('Full eligibility must be a center-eligible subset')
        if index==order[0]:first_payload=payload
        attempts.append({'vehicle_index':index,'center_eligible':list(center),'full_eligible':list(full)})
        if center and fallback is None:fallback=(index,payload,list(center))
        if mode=='center_retry' and center:return index,payload,list(center),attempts,'first_center_eligible'
        if mode=='prefer_full' and full:return index,payload,list(full),attempts,'first_full_quad_eligible'
    if fallback is not None:return *fallback,attempts,'retain_first_usable_center'
    return order[0],first_payload,[],attempts,'retain_top_vehicle_no_eligible_plate'

class AssociationAdapter:
    def __init__(self,engine,image,arm,mode):
        if arm!='A1' or mode not in ['center_retry','prefer_full']:raise ValueError('Experimental containment mode required')
        self.engine,self.image,self.mode=engine,image,mode;self.original=engine._detect;self.box=None;self.window=None
        self.probed=None;self.probe_window=None;self.chosen_eligible=[]
        self.details={'arm':mode,'eligible_indices':[],'selected_index':None,'rejection_reason':None,'detector_cache_reused':False,
            'plate_probe_calls':0,'plate_probe_ms':0.,'selected_plate_probe_reused':False,'vehicle_attempts':[],
            'selected_raw_vehicle_index':None,'raw_vehicle_count':0,'unexamined_vehicle_count':0,'selection_reason':None,
            'vehicle_ownership_review_required':False,'all_center_eligible_indices':[]}
    def __call__(self,model,pixels):
        e=self.engine
        if model is e.models.vc_model:
            result=self.original(model,pixels)
            if result.boxes is None or not len(result.boxes):return result
            boxes=result.boxes.xyxy.cpu().numpy();scores=result.boxes.conf.cpu().numpy()
            def probe(index):
                window=GEOMETRY.window_for(boxes[index],self.image.shape);x1,y1,x2,y2=window
                if x2<=x1 or y2<=y1:return (None,window),[],[]
                start=time.perf_counter();plates=self.original(e.models.plate_model,self.image[y1:y2,x1:x2]);e._sync()
                self.details['plate_probe_ms']+=(time.perf_counter()-start)*1000;self.details['plate_probe_calls']+=1
                quads=[] if plates.obb is None else plates.obb.xyxyxyxy.cpu().numpy()
                center=CENTER.eligible_indices(quads,boxes[index],window[:2]);full=[i for i in GEOMETRY.quad_eligible(quads,boxes[index],window[:2]) if i in center]
                return (plates,window),center,full
            selected,payload,eligible,attempts,reason=choose(boxes.tolist(),scores.tolist(),probe,self.mode)
            if payload is not None:self.probed,self.probe_window=payload
            self.chosen_eligible=eligible;self.box=boxes[selected].tolist();self.window=GEOMETRY.window_for(boxes[selected],self.image.shape)
            self.details.update(raw_vehicle_count=len(boxes),selected_raw_vehicle_index=selected,vehicle_attempts=attempts,
                unexamined_vehicle_count=len(boxes)-len(attempts),selection_reason=reason,
                vehicle_ownership_review_required=sum(bool(v.get('center_eligible')) for v in attempts)>1)
            return result[[selected]]
        if model is e.models.plate_model:
            if self.probed is not None:
                x1,y1,x2,y2=self.probe_window
                if self.probe_window!=self.window or not e.np.array_equal(pixels,self.image[y1:y2,x1:x2]):raise ValueError('Probe/recognition crop mismatch')
                result=self.probed;self.probed=None;self.details['selected_plate_probe_reused']=True
            else:result=self.original(model,pixels)
            if result.obb is None:return result
            quads=result.obb.xyxyxyxy.cpu().numpy();scores=result.obb.conf.cpu().numpy()
            center=CENTER.eligible_indices(quads,self.box,self.window[:2]);eligible=self.chosen_eligible
            if not set(eligible).issubset(center):raise ValueError('Selected eligibility changed')
            chosen=max(eligible,key=lambda i:float(scores[i])) if eligible else None
            self.details.update(vehicle_box=self.box,window=self.window,proposal_count=len(quads),eligible_indices=eligible,selected_index=chosen,
                all_center_eligible_indices=center,candidates=[{'index':i,'confidence':float(scores[i]),'quad_global':(q+e.np.asarray(self.window[:2])).tolist()} for i,q in enumerate(quads)])
            if not eligible and len(quads):self.details['rejection_reason']='no_plate_center_inside_selected_vehicle'
            return result[eligible]
        return self.original(model,pixels)
