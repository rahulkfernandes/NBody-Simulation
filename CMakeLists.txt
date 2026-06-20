cmake_minimum_required(VERSION 3.0)
project(nbody_gpu LANGUAGES CXX CUDA)

find_package(OpenGL REQUIRED)
find_package(GLUT REQUIRED)

find_package(CUDAToolkit REQUIRED)

add_executable(nbody_gpu nbody_gpu.cu)
target_link_libraries(nbody_gpu 
    ${OPENGL_LIBRARIES} 
    ${GLUT_LIBRARIES}
    ${CUDA_LIBRARIES}
)