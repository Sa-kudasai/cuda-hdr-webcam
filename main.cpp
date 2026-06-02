#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <iostream>

// Declare our CUDA wrapper function
extern "C" void launchToneMap(unsigned char* d_in, unsigned char* d_out, 
                              int width, int height, 
                              float exposure, float gamma, float saturation);

int main() {
    // Open the webcam
    cv::VideoCapture cap(0);
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open webcam!" << std::endl;
        return -1;
    }

    // Capture one frame to get dimensions
    cv::Mat frame;
    cap >> frame;
    int width = frame.cols;
    int height = frame.rows;
    size_t frameBytes = width * height * 3 * sizeof(unsigned char);

    std::cout << "Webcam running at " << width << "x" << height << std::endl;

    // Allocate GPU memory
    unsigned char *d_input, *d_output;
    cudaMalloc(&d_input, frameBytes);
    cudaMalloc(&d_output, frameBytes);

    // Create an OpenCV matrix to hold the final processed image from the GPU
    cv::Mat processedFrame(height, width, CV_8UC3);

    // Real-Time Video Loop
    while (true) {
        cap >> frame; 
        if (frame.empty()) break;

        // SAFETY FIX: If the USB webcam sends 4 channels (BGRA), force it to 3 channels (BGR)
        if (frame.channels() == 4) {
            cv::cvtColor(frame, frame, cv::COLOR_BGRA2BGR);
        }

        // Copy frame from CPU RAM to GPU VRAM
        cudaMemcpy(d_input, frame.data, frameBytes, cudaMemcpyHostToDevice);

        // Run the CUDA Kernel (Parameters: input, output, width, height, exposure, gamma, saturation)
        launchToneMap(d_input, d_output, width, height, 2.0f, 2.2f, 1.2f);

        // CHECK ENGINE LIGHT: Catch any silent GPU crashes
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            std::cerr << "\nCUDA KERNEL CRASHED: " << cudaGetErrorString(err) << std::endl;
            break; 
        }

        // Copy processed frame from GPU VRAM back to CPU RAM
        cudaMemcpy(processedFrame.data, d_output, frameBytes, cudaMemcpyDeviceToHost);

        // Display the images side-by-side
        cv::imshow("Original Webcam", frame);
        cv::imshow("CUDA HDR Tone Mapped", processedFrame);

        // Press 'q' or 'ESC' to quit
        char key = (char)cv::waitKey(1);
        if (key == 27 || key == 'q') break;
    }

    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    cap.release();
    cv::destroyAllWindows();

    return 0;
}