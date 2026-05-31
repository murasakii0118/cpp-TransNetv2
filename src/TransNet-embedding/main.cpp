#include <torch/script.h>
#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <thread>
#include <sstream>

#include "../common/common.h"
#include "model_data.h"

int main(int argc, char* argv[]) {
    if (argc < 2 || argc > 3) {
        std::cerr << "Usage: transnet <video_path> [output_dir]" << std::endl;
        return 1;
    }

    std::string video_path = argv[1];
    std::string output_dir = (argc == 3) ? argv[2] : "./output";

    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::cerr << "Error opening video file: " << video_path << std::endl;
        return 1;
    }

    int num_frames = (int)cap.get(cv::CAP_PROP_FRAME_COUNT);
    int width = 48;
    int height = 27;
    
    cap.release();

    std::cout << "Video opened: " << num_frames << " frames" << std::endl;

    torch::jit::script::Module module;
    try {
        const char* data_ptr = reinterpret_cast<const char*>(transnet::model_data);
        std::string model_str(data_ptr, transnet::model_data_size);
        std::istringstream model_stream(model_str);
        module = torch::jit::load(model_stream);
        module.eval();
        std::cout << "Model loaded from embedded data" << std::endl;
    } catch (const c10::Error& e) {
        std::cerr << "Error loading model: " << e.what() << std::endl;
        return 1;
    }

    const int num_threads = 4;
    int frames_per_thread = (num_frames + num_threads - 1) / num_threads;
    
    std::cout << "Running inference with " << num_threads << " threads..." << std::endl;

    std::vector<ThreadResult> results(num_threads);
    std::vector<std::thread> threads;
    
    for (int t = 0; t < num_threads; ++t) {
        int start_frame = t * frames_per_thread;
        int end_frame = std::min(start_frame + frames_per_thread, num_frames);
        
        if (start_frame >= num_frames) break;
        
        threads.emplace_back(process_segment, std::ref(video_path), start_frame, end_frame,
                            std::ref(module), std::ref(results[t]), width, height);
    }
    
    for (auto& thread : threads) {
        thread.join();
    }

    std::vector<float> all_single(num_frames);
    std::vector<float> all_many(num_frames);
    
    for (auto& result : results) {
        if (result.single_preds.empty()) continue;
        
        int idx = result.start_frame;
        for (float val : result.single_preds) {
            if (idx < num_frames) all_single[idx++] = val;
        }
        
        idx = result.start_frame;
        for (float val : result.many_preds) {
            if (idx < num_frames) all_many[idx++] = val;
        }
    }

    save_results(output_dir, all_single, all_many, num_frames);
    
    std::cout << "Inference completed!" << std::endl;
    return 0;
}