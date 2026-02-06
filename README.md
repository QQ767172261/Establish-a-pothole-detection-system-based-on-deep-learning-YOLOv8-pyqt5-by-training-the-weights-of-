基于深度学习YOLOv8➕pyqt5的道路坑洼检测系统

@[toc]
以下为你及代码仅供参考学习使用。
如何训练2000张道路坑洼数据集 yolo数据集

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/44379f49e8e64f14a78d44f53c270eba.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/aac5278ef6b14bb792246c6bec53a304.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/125878e1518d40fd88f701c62b1b7a10.png)
了构建一个基于YOLOv8和PyQt5的道路坑洼检测系统，从环境搭建、数据准备、模型训练到系统集成逐步进行。以下是详细的步骤和代码示例。仅供参考学习。

## 一、环境搭建

### 1. 安装CUDA驱动
确保你的系统已安装合适的CUDA版本。可以使用以下命令检查当前的CUDA版本：
```bash
nvidia-smi
```
如果需要安装或更新CUDA，请根据你的操作系统选择相应的安装方法。

### 2. 安装Anaconda
下载并安装Anaconda以方便管理Python虚拟环境和依赖项。
```bash
# 下载Anaconda
curl -O https://repo.anaconda.com/archive/Anaconda3-2023.07-Linux-x86_64.sh

# 安装Anaconda
bash Anaconda3-2023.07-Linux-x86_64.sh

# 初始化conda环境
source ~/.bashrc
```

### 3. 创建Python虚拟环境
创建一个新的Python环境，并安装必要的依赖项。
```bash
conda create -n road_detection python=3.9
conda activate road_detection

pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python pycocotools matplotlib numpy pandas openpyxl PyQt5
```

## 二、数据准备

假设你已经有2000张道路坑洼图像的数据集，并且这些图像已经按照YOLO格式标注（每张图片对应一个txt文件，包含边界框信息）。

### 数据集结构
确保数据集按如下结构组织：
```
road_pothole_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

创建`data.yaml`文件用于配置数据集路径和类别信息：
```yaml
train: ./road_pothole_dataset/images/train
val: ./road_pothole_dataset/images/val
test: ./road_pothole_dataset/images/test

nc: 1
names: ['pothole']
```

## 三、模型训练

### 下载预训练权重
```bash
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt
```

### 训练脚本
```python
from ultralytics import YOLO
import datetime

model = YOLO('yolov8n.pt')

current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

results = model.train(
    data='data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name=f'road_pothole_{current_time}',
    project='runs/road_pothole',
    pretrained=True,
    optimizer='AdamW',
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3,
    box=0.05,
    cls=0.5,
    dfl=1.5,
    hsv_h=0.015,
    hsv_s=0.7, 
    hsv_v=0.4,
    degrees=0,
    translate=0.1,
    scale=0.5,
    shear=0,
    perspective=0.0001,
    flipud=0.5,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.2,
    copy_paste=0.3,
    close_mosaic=10,
    verbose=True
)
```

## 四、构建基于YOLOv8和PyQt5的道路坑洼检测系统

### 1. 设计PyQt5界面

首先，设计一个简单的GUI界面，允许用户加载图像并显示检测结果。

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QFileDialog
from PyQt5.QtGui import QPixmap, QImage
import cv2
from ultralytics import YOLO

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Road Pothole Detection System")
        self.setGeometry(100, 100, 800, 600)

        self.image_label = QLabel(self)
        self.image_label.setGeometry(10, 10, 780, 500)

        self.load_button = QPushButton("Load Image", self)
        self.load_button.setGeometry(10, 520, 100, 30)
        self.load_button.clicked.connect(self.load_image)

        self.detect_button = QPushButton("Detect", self)
        self.detect_button.setGeometry(120, 520, 100, 30)
        self.detect_button.clicked.connect(self.detect)

        self.model = YOLO('runs/road_pothole/road_pothole_20250630_100000/best.pt')  # 使用实际路径替换

    def load_image(self):
        fname, _ = QFileDialog.getOpenFileName(self, 'Open file', '', "Image files (*.jpg *.png)")
        if fname:
            self.image_path = fname
            self.display_image(fname)

    def display_image(self, image_path):
        pixmap = QPixmap(image_path)
        self.image_label.setPixmap(pixmap)

    def detect(self):
        results = self.model(self.image_path)
        result = results[0]
        annotated_frame = result.plot()
        height, width, channel = annotated_frame.shape
        bytes_per_line = 3 * width
        q_img = QImage(annotated_frame.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        self.image_label.setPixmap(QPixmap.fromImage(q_img))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

### 2. 运行系统
保存上述代码为`main.py`，然后运行它：
```bash
python main.py
```

这将启动一个窗口应用程序，允许用户加载图像并通过点击“Detect”按钮来检测图像中的道路坑洼。

---


