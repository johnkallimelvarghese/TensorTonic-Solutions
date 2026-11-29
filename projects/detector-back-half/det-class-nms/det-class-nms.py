import torch

def calculate_iou(box1,box2):
    x_left=max(box1[0],box2[0])
    y_top=max(box1[1],box2[1])

    x_right=min(box1[2],box2[2])
    y_bottom=min(box1[3],box2[3])

    intersecting_width=max(0,x_right-x_left)
    intersecting_height=max(0,y_bottom-y_top)

    intersection=intersecting_width*intersecting_height

    area1=(box1[2]-box1[0])*(box1[3]-box1[1])
    area2=(box2[2]-box2[0])*(box2[3]-box2[1])

    union=area2+area1-intersection

    return intersection/union

def nms(boxes: torch.Tensor, scores: torch.Tensor, classes: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """
    Returns the int64 indices of the boxes that survive, in order of decreasing score.
    """
    if len(boxes)==0:
        return torch.empty(0,dtype=torch.int64,device=boxes.device)

    order=sorted(
        range(len(boxes)),key= lambda i: (-scores[i].item(),i)
    )
    keep=[]
    removed=set()

    for i in order:

        if i in removed:
            continue
        keep.append(i)

        for j in order:

            if j==i or j in removed:
                continue

            if classes[i]!=classes[j]:
                continue

            iou=calculate_iou(boxes[i],boxes[j])

            if iou>iou_threshold:
                removed.add(j)

    return torch.tensor(keep,dtype=torch.int64,device=boxes.device)
                
