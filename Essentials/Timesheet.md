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


https://github.com/opencv/opencv/tree/4.7.0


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
