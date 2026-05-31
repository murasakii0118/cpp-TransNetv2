#include "common.h"
#include <torch/script.h>
#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <filesystem>
#include <iomanip>
#include <vector>
#include <string>

std::vector<int> get_scenes(const std::vector<float>& preds, float thresh) {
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

void save_results(const std::string& output_dir, const std::vector<float>& all_single,
                  const std::vector<float>& all_many, int num_frames) {
    std::filesystem::create_directories(output_dir);
    
    std::string pred_path = output_dir + "/predictions.txt";
    std::ofstream pred_file(pred_path);
    
    if (!pred_file.is_open()) {
        std::cerr << "Error opening predictions file for writing" << std::endl;
        return;
    }
    
    for (int i = 0; i < num_frames; ++i) {
        pred_file << std::fixed << std::setprecision(6) 
                  << all_single[i] << " " << all_many[i] << "\n";
    }
    pred_file.close();
    
    std::vector<int> scenes = get_scenes(all_many, 0.5f);
    
    std::string scenes_path = output_dir + "/scenes.txt";
    std::ofstream scenes_file(scenes_path);
    
    if (!scenes_file.is_open()) {
        std::cerr << "Error opening scenes file for writing" << std::endl;
        return;
    }
    
    for (size_t i = 0; i < scenes.size(); ++i) {
        if (i > 0) scenes_file << "\n";
        scenes_file << scenes[i];
        if (i + 1 < scenes.size()) {
            scenes_file << " " << scenes[i + 1] - 1;
        }
    }
    scenes_file.close();
    
    std::cout << "Predictions saved to " << pred_path << std::endl;
    std::cout << "Scenes saved to " << scenes_path << std::endl;
}