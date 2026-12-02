import time
from ultralytics import YOLO
t = time.time()
m = YOLO("yolo11s.pt")
out = m.export(format="engine", half=True, imgsz=640, device=0,
               simplify=False, workspace=4, batch=1, dynamic=False)
print(f"\nEXPORT_DONE {out}  in {time.time()-t:.0f}s")
