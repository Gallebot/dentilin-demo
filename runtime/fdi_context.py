"""Optional joint selection of existing dental proposals; missing positions stay missing."""
import numpy as np
import torch
from torchvision.ops import box_iou


def validate_context(context):
    if not isinstance(context,dict):
        raise ValueError('El contexto FDI debe ser un objeto.')
    means=np.asarray(context.get('means'),dtype=float)
    stds=np.asarray(context.get('stds'),dtype=float)
    strength=float(context.get('strength',-1))
    if (context.get('format_version')!=1 or means.shape!=(32,2) or stds.shape!=(32,2)
            or not np.isfinite(means).all() or not np.isfinite(stds).all()
            or (means<0).any() or (means>1).any() or (stds<.01).any() or (stds>1).any()
            or not np.isfinite(strength) or not 0<=strength<=.1):
        raise ValueError('El contexto FDI no tiene un formato válido.')
    return means,stds,strength


def proposal_groups(prediction):
    masks=prediction['masks'].bool()
    overlaps=box_iou(prediction['boxes'],prediction['boxes'])
    areas=masks.flatten(1).sum(1)
    groups=[-1]*len(masks)
    anchors=[]
    for i in torch.argsort(prediction['scores'],descending=True).tolist():
        for group,j in enumerate(anchors):
            if overlaps[i,j]>=.8:
                intersection=(masks[i]&masks[j]).sum()
                union=areas[i]+areas[j]-intersection
                if union and intersection/union>=.85:
                    groups[i]=group
                    break
        if groups[i]<0:
            groups[i]=len(anchors)
            anchors.append(i)
    return groups


def select_fdi_indices(prediction,context=None,size=None,threshold=.5,groups=None):
    if context is None:
        seen,keep=set(),[]
        for index in torch.argsort(prediction['scores'],descending=True).tolist():
            label=int(prediction['labels'][index])
            if label not in seen:
                seen.add(label);keep.append(index)
        return torch.tensor(keep,dtype=torch.int64)
    means,stds,strength=validate_context(context)
    if not len(prediction['scores']):
        return torch.empty(0,dtype=torch.int64)
    from scipy.optimize import linear_sum_assignment
    groups=proposal_groups(prediction) if groups is None else groups
    count=max(groups)+1
    utilities=np.full((count,32+count),-1e6)
    utilities[:,32:]=0
    indices={}
    boxes=prediction['boxes'].numpy()
    centers=(boxes[:,:2]+boxes[:,2:])/2/np.asarray(size)
    for index,(group,label,score) in enumerate(zip(groups,prediction['labels'].tolist(),prediction['scores'].tolist())):
        column=label-1
        distance=min(float((((centers[index]-means[column])/stds[column])**2).sum()),25.)
        value=np.log(max(score,1e-8)/threshold)-strength*distance/2
        if value>utilities[group,column]:
            utilities[group,column]=value;indices[group,column]=index
    rows,columns=linear_sum_assignment(utilities,maximize=True)
    keep=[indices[row,column] for row,column in zip(rows,columns) if column<32 and utilities[row,column]>0]
    keep.sort(key=lambda index:float(prediction['scores'][index]),reverse=True)
    return torch.tensor(keep,dtype=torch.int64)
