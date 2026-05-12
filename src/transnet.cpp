#include <torch/script.h>
#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <iomanip>
#include <sstream>
#include <cstdint>
#include <thread>
#include <mutex>
#include <filesystem>

#include "model_data.h"

struct ThreadResult {
    int start_frame;
    std::vector<float> single_preds;
    std::vector<float> many_preds;
};

std::vector<int> get_scenes(const std::vector<float>& preds, float thresh = 0.5f) {
    std::vector<int> scenes;
    scenes.push_back(0);
    for (size_t i = 0; i < preds.size(); ++i) {
        if (preds[i] >= thresh) {
            scenes.push_back((int)i + 1);
        }
    }
    return scenes;
}

void process_segment(const std::string& video_path, int start_frame, int end_frame,
                     torch::jit::script::Module& module,
                     ThreadResult& result, int width, int height) {
    
    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::cerr << "Error opening video file in thread" << std::endl;
        return;
    }
    
    torch::NoGradGuard no_grad;
    
    int num_frames = end_frame - start_frame;
    cap.set(cv::CAP_PROP_POS_FRAMES, start_frame);
    
    torch::Tensor input = torch::zeros({1, num_frames, height, width, 3}, torch::kUInt8);
    
    for (int t = 0; t < num_frames; ++t) {
        cv::Mat frame;
        cap >> frame;
        if (frame.empty()) break;
        
        cv::resize(frame, frame, cv::Size(width, height));
        cv::cvtColor(frame, frame, cv::COLOR_BGR2RGB);
        
        for (int h = 0; h < height; ++h) {
            for (int w = 0; w < width; ++w) {
                cv::Vec3b pixel = frame.at<cv::Vec3b>(h, w);
                input[0][t][h][w][0] = pixel[0];
                input[0][t][h][w][1] = pixel[1];
                input[0][t][h][w][2] = pixel[2];
            }
        }
    }
    
    cap.release();
    
    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(input);
    
    auto outputs = module.forward(inputs);
    auto output_tuple = outputs.toTuple();
    
    torch::Tensor single = output_tuple->elements()[0].toTensor();
    torch::Tensor many = output_tuple->elements()[1].toTensor();
    
    single = torch::sigmoid(single);
    many = torch::sigmoid(many);
    
    auto single_cpu = single.squeeze().cpu().contiguous();
    auto many_cpu = many.squeeze().cpu().contiguous();
    
    result.start_frame = start_frame;
    result.single_preds.resize(single_cpu.numel());
    result.many_preds.resize(many_cpu.numel());
    
    std::copy(single_cpu.data_ptr<float>(), 
              single_cpu.data_ptr<float>() + single_cpu.numel(), 
              result.single_preds.begin());
    std::copy(many_cpu.data_ptr<float>(), 
              many_cpu.data_ptr<float>() + many_cpu.numel(), 
              result.many_preds.begin());
    
    std::cout << "Thread completed: frames " << start_frame << "-" << end_frame << std::endl;
}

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

    // Create output directory if it doesn't exist
    std::filesystem::create_directories(output_dir);

    std::string pred_path = output_dir + "/predictions.txt";
    std::ofstream pred_file(pred_path);
    if (!pred_file.is_open()) {
        std::cerr << "Error creating predictions file" << std::endl;
        return 1;
    }
    for (size_t i = 0; i < all_single.size(); ++i) {
        pred_file << std::fixed << std::setprecision(6) << all_single[i] << " " << all_many[i] << std::endl;
    }
    pred_file.close();
    std::cout << "Predictions saved to " << pred_path << std::endl;

    std::vector<int> scenes = get_scenes(all_single);
    std::string scenes_path = output_dir + "/scenes.txt";
    std::ofstream scenes_file(scenes_path);
    if (!scenes_file.is_open()) {
        std::cerr << "Error creating scenes file" << std::endl;
        return 1;
    }
    for (size_t i = 0; i < scenes.size() - 1; ++i) {
        scenes_file << scenes[i] << " " << (scenes[i + 1] - 1) << std::endl;
    }
    if (!scenes.empty()) {
        scenes_file << scenes.back() << " " << (num_frames - 1) << std::endl;
    }
    scenes_file.close();
    std::cout << "Scenes saved to " << scenes_path << std::endl;

    std::cout << "Inference completed!" << std::endl;
    return 0;
}
