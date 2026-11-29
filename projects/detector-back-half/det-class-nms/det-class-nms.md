## What the threshold trades off

A low threshold removes duplicates aggressively, but in a crowd it also removes real neighbours that overlap each other. A high threshold keeps neighbours but lets duplicates through, and every duplicate counts as a false positive. RetinaNet uses 0.5; Faster R-CNN's proposal stage uses 0.7.

## Softer alternatives

Soft-NMS (Bodla et al., 2017) lowers the scores of overlapping boxes instead of deleting them, which helps most in crowded scenes. DETR (Carion et al., 2020) trains the detector to produce one box per object through set matching, so it needs no NMS at all.

## Class-agnostic NMS

Running NMS across all classes at once deletes correct detections of different classes that overlap, such as a rider and a horse. Some pipelines want that, but it should be a deliberate choice.