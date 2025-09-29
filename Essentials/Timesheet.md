# OpenCV CMAKE Configuration
## Version
- OpenCV 4.7.0
- CMake 3.26.3

## Steps
1. Specify this parameter in cmake GUI
OPENCV_EXTRA_MODULES_PATH=path/to/opencv_contrib/modules
```bash
e.g. C:/opencv/opencv-4.x/opencv-contrib/modules
```
Note:
Do not add default opencv/modules
it should be path/to/opencv_contrib/modules
https://stackoverflow.com/questions/68334462/unable-to-install-opencv-python-on-m1-mac


2. Install BLAS
```bash
vcpkg install blas
```

3. Install LAPACK
```bash
vcpkg install lapack
```

4. CMAKE_PREFIX_PATH C:/vcpkg/installed/x64-windows

5. Install Eigen3
```bash
vcpkg install eigen3
```

6. Install OpenBLAS
```bash
vcpkg install openblas
```

7. Install Dlib
```bash
vcpkg install dlib
```

8. BUILD_opencv_world=ON


OpenCV = https://github.com/opencv/opencv/commit/725e440d278aca07d35a5e8963ef990572b07316 = 725e440
OpenCV_contrib = https://github.com/opencv/opencv_contrib/commit/e247b680a6bd396f110274b6c214406a93171350 = e247b68


## Download a pretrained recognition model
```bash
python src/doctr_model.py
```
(Because of dep issues it fails to compile)
# Download a pretrained recognition model
model = ocr_predictor(pretrained=True)

(On MacOS)
```bash
pip uninstall numpy
pip install numpy==1.25.2

pip install opencv-python==4.7.0.72
pip install pybind11

git clone https://github.com/opencv/opencv.git
cd opencv
mkdir build && cd build
cmake -D CMAKE_BUILD_TYPE=Release -D CMAKE_INSTALL_PREFIX=/usr/local \
      -D PYTHON3_EXECUTABLE=$(which python) ..
make -j$(sysctl -n hw.ncpu)
make install
```


### 22.08.25, 12:40:56
To use sample files make sure that you declared variables using =

```bash
example_dnn_scene_text_recognition -mp=path/to/crnn_cs.onnx -i=path/to/an/image -rgb=1 -vp=/path/to/alphabet_94.txt
```

### 01.09.25, 14:11:38

WE can convert any model to onnx using the following command:
```bash
python src/convert_to_onnx.py --weights resnet18.pth --output resnet18.onnx --input_size 1 3 224 224
```
Breakdown
	•	python src/convert_to_onnx.py
Runs the Python script convert_to_onnx.py located inside the src/ directory.
This script is responsible for converting a PyTorch model into the ONNX format.
	•	--weights resnet18.pth
Specifies the path to the trained model weights in PyTorch format (.pth).
Here, it’s using a ResNet-18 checkpoint file called resnet18.pth.
	•	--output resnet18.onnx
Defines the name of the ONNX file to be saved.
After conversion, the model will be stored as resnet18.onnx.
	•	--input_size 1 3 224 224
Defines the input tensor shape expected by the model:
	•	1 → batch size (process one image at a time)
	•	3 → number of channels (RGB image)
	•	224 → height of the image in pixels
	•	224 → width of the image in pixels

In plain words

This command converts a trained ResNet18 PyTorch model (resnet18.pth) into ONNX format (resnet18.onnx), assuming the model expects RGB images of size 224×224 as input, with a batch size of 1.

### Model Comparison

| Model Name | Link | Channels | German | Height | Width | Weights       | PyTorch |Detection/Recognition |
|------------|------|----------|--------|--------|-------|---------------|---------|---------|
| Tessaract OCR   | -    | 3        | ✅     | 224    | 224   | |      |D |
| EasyOCR   | -    | 3        | ✅     | 224    | 224   | |      |D |


### 25.09.25, 10:18:36

### template_v11

- Epochs - 10 (Higher the better)
- Batch - 8 (Higher the better)
- imgsz = 640 (Higher the better)
- Optimizer - Adam AdamW(Stable) or SGD for better results but unstable
- lr0 - (Auto-Tunes by Yolo)

### template_v1
- Epochs - 60 (Higher the better)
- Batch - 8 (Higher the better)
- imgsz = 640 (Higher the better)
- Optimizer - AdamW
- lr0 - 0.001

## EasyOCR Train My Own Model

I need
- yourmodel.pth
- yourmodel.yaml
  ```bash
  network_params:
    input_channel: 1
    output_channel: 256
    hidden_size: 256
  imgH: 64
  lang_list:
           - 'en'
  character_list: 0123456789!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~ €ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz
  ```
- yourmodel.py

- .jpg files
- labels.csv
```bash
  - filename: 1.jpg
  - words:
```


### yourmodel.py
1. Input Requirements
- Prefferably Grayscale_images ```channels=1``` (_RGB also suppported_)
- Input height should be divisible by 16 and ≥ 32 to avoid collapsing dimensions - _**32px = 2.71mm at 300DPI**_

2. Feature Extraction(CNN)
- Purpose: Extract visual features from raw images

3. Sequence Modeling(BiLSTM)
- Purpose: Model sequential letters in a word along the width
- Input shape: ```[batch_size, seq_len, feature_size]```

4. Prediction Layer
- Purpose: Map each feature vector to a character
- Output: ```[batch_size, seq_len, num_classes]```

5. Pooling and Reshaping
- Purpose: Adaptive pooling converts CNN output to a sequence-friendly shape

6. Loss Function
- Purpose: Calculate the loss between predicted and ground truth labels
- CTC Loss Function - 0.0001

7. Data Augmentation
- Purpose: Enhance model robustness by introducing variations in training data
- Techniques: rotate, warp, blur
