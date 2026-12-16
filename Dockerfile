FROM nvcr.io/nvidia/pytorch:25.10-py3
RUN python -m pip install --no-cache-dir \
        numpy==2.1.0 pillow==12.0.0 shapely==2.2.0 PyYAML==6.0.3 \
        opencv-python-headless==5.1.0.95 matplotlib==3.10.7 psutil==7.1.0 \
        requests==2.32.5 polars==2.2.0 nvidia-ml-py==13.580.82 \
        httpx==0.28.1 ultralytics-platform==0.1.132 ultralytics-thop==2.2.5 && \
    python -m pip install --no-cache-dir --no-deps ultralytics==8.4.226 && \
    python -c "import cv2, torch, torchvision; from ultralytics import YOLO; print(torch.__version__, torchvision.__version__, cv2.__version__)"
WORKDIR /project
