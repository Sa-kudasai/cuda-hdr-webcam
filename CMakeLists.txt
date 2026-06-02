cmake_minimum_required(VERSION 3.18)
project(CUDA_Webcam_HDR LANGUAGES CXX CUDA)

# 1. Match your specific physical GPU to prevent black screens
set(CMAKE_CUDA_ARCHITECTURES native)

# 2. Find OpenCV
set(OpenCV_DIR "C:/opencv/build")
find_package(OpenCV REQUIRED)

# 3. Combine the files into an executable
add_executable(WebcamHDR main.cpp tonemap.cu)

# 4. Link OpenCV libraries
target_link_libraries(WebcamHDR ${OpenCV_LIBS})
set_target_properties(WebcamHDR PROPERTIES CXX_STANDARD 14)