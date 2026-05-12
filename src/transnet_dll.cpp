#include "transnet_dll.h"
#include <torch/script.h>
#include <torch/torch.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <thread>
#include <mutex>
#include <algorithm>
#include <cstring>
#include <filesystem>

#include "model_data.h"

struct ThreadResult {
    int start_frame;
    std::vector<float> single_preds;
    std::vector<float> many_preds;
};

class TransNetImpl {
public:
    std::string video_path_;
    std::string folder_path_;
    bool use_folder_;
    int num_threads_;
    int num_frames_;
    int width_;
    int height_;
    
    torch::jit::script::Module module_;
    bool module_loaded_;
    
    std::vector<float> all_single_;
    std::vector<float> all_many_;
    
    TransNetImpl() : num_threads_(1), num_frames_(0), width_(48), height_(27),
                     use_folder_(false), module_loaded_(false) {}
    
    bool loadModule() {
        if (module_loaded_) return true;
        try {
            const char* data_ptr = reinterpret_cast<const char*>(transnet::model_data);
            std::string model_str(data_ptr, transnet::model_data_size);
            std::istringstream model_stream(model_str);
            module_ = torch::jit::load(model_stream);
            module_.eval();
            module_loaded_ = true;
            return true;
        } catch (const c10::Error& e) {
            std::cerr << "Error loading model: " << e.what() << std::endl;
            return false;
        }
    }
    
    void loadVideoFrames(const std::string& video_path, std::vector<cv::Mat>& frames) {
        cv::VideoCapture cap(video_path);
        if (!cap.isOpened()) {
            throw std::runtime_error("Error opening video file");
        }
        
        num_frames_ = (int)cap.get(cv::CAP_PROP_FRAME_COUNT);
        frames.reserve(num_frames_);
        
        while (true) {
            cv::Mat frame;
            cap >> frame;
            if (frame.empty()) break;
            frames.push_back(frame);
        }
        cap.release();
    }
    
    void processSegment(const std::string& video_path, int start_frame, int end_frame,
                        ThreadResult& result) {
        cv::VideoCapture cap(video_path);
        if (!cap.isOpened()) {
            throw std::runtime_error("Error opening video file in thread");
        }
        
        torch::NoGradGuard no_grad;
        
        int segment_frames = end_frame - start_frame;
        cap.set(cv::CAP_PROP_POS_FRAMES, start_frame);
        
        torch::Tensor input = torch::zeros({1, segment_frames, height_, width_, 3}, torch::kUInt8);
        
        for (int t = 0; t < segment_frames; ++t) {
            cv::Mat frame;
            cap >> frame;
            if (frame.empty()) break;
            
            cv::resize(frame, frame, cv::Size(width_, height_));
            cv::cvtColor(frame, frame, cv::COLOR_BGR2RGB);
            
            for (int h = 0; h < height_; ++h) {
                for (int w = 0; w < width_; ++w) {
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
        
        auto outputs = module_.forward(inputs);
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
    }
    
    void runInferenceSingleThread() {
        std::vector<cv::Mat> frames;
        loadVideoFrames(video_path_, frames);
        num_frames_ = (int)frames.size();
        
        torch::NoGradGuard no_grad;
        
        int batch_size = 128;
        all_single_.clear();
        all_many_.clear();
        all_single_.reserve(num_frames_);
        all_many_.reserve(num_frames_);
        
        for (int i = 0; i < num_frames_; i += batch_size) {
            int start = i;
            int end = std::min(i + batch_size, num_frames_);
            int batch_frames = end - start;
            
            torch::Tensor input = torch::zeros({1, batch_frames, height_, width_, 3}, torch::kUInt8);
            
            for (int t = 0; t < batch_frames; ++t) {
                cv::Mat& frame = frames[start + t];
                cv::resize(frame, frame, cv::Size(width_, height_));
                cv::cvtColor(frame, frame, cv::COLOR_BGR2RGB);
                
                for (int h = 0; h < height_; ++h) {
                    for (int w = 0; w < width_; ++w) {
                        cv::Vec3b pixel = frame.at<cv::Vec3b>(h, w);
                        input[0][t][h][w][0] = pixel[0];
                        input[0][t][h][w][1] = pixel[1];
                        input[0][t][h][w][2] = pixel[2];
                    }
                }
            }
            
            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(input);
            
            auto outputs = module_.forward(inputs);
            auto output_tuple = outputs.toTuple();
            
            torch::Tensor single = output_tuple->elements()[0].toTensor();
            torch::Tensor many = output_tuple->elements()[1].toTensor();
            
            single = torch::sigmoid(single);
            many = torch::sigmoid(many);
            
            auto single_cpu = single.squeeze().cpu().contiguous();
            auto many_cpu = many.squeeze().cpu().contiguous();
            
            float* single_ptr = single_cpu.data_ptr<float>();
            float* many_ptr = many_cpu.data_ptr<float>();
            
            for (int j = 0; j < batch_frames; ++j) {
                all_single_.push_back(single_ptr[j]);
                all_many_.push_back(many_ptr[j]);
            }
        }
    }
    
    void runInferenceMultiThread() {
        std::vector<cv::Mat> frames;
        loadVideoFrames(video_path_, frames);
        num_frames_ = (int)frames.size();
        
        int frames_per_thread = (num_frames_ + num_threads_ - 1) / num_threads_;
        std::vector<ThreadResult> results(num_threads_);
        std::vector<std::thread> threads;
        
        for (int t = 0; t < num_threads_; ++t) {
            int start_frame = t * frames_per_thread;
            int end_frame = std::min(start_frame + frames_per_thread, num_frames_);
            
            if (start_frame >= num_frames_) break;
            
            threads.emplace_back(&TransNetImpl::processSegment, this,
                               std::ref(video_path_), start_frame, end_frame,
                               std::ref(results[t]));
        }
        
        for (auto& thread : threads) {
            thread.join();
        }
        
        all_single_.resize(num_frames_);
        all_many_.resize(num_frames_);
        
        for (auto& result : results) {
            if (result.single_preds.empty()) continue;
            
            int idx = result.start_frame;
            for (float val : result.single_preds) {
                if (idx < num_frames_) all_single_[idx++] = val;
            }
            
            idx = result.start_frame;
            for (float val : result.many_preds) {
                if (idx < num_frames_) all_many_[idx++] = val;
            }
        }
    }
    
    void runInferenceFolder() {
        std::vector<std::string> image_files;
        image_files.reserve(10000);
        
        std::vector<std::string> extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"};
        
        for (const auto& entry : std::filesystem::directory_iterator(folder_path_)) {
            if (entry.is_regular_file()) {
                std::string ext = entry.path().extension().string();
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                if (std::find(extensions.begin(), extensions.end(), ext) != extensions.end()) {
                    image_files.push_back(entry.path().string());
                }
            }
        }
        
        std::sort(image_files.begin(), image_files.end());
        num_frames_ = (int)image_files.size();
        
        torch::NoGradGuard no_grad;
        
        all_single_.clear();
        all_many_.clear();
        all_single_.reserve(num_frames_);
        all_many_.reserve(num_frames_);
        
        int batch_size = 128;
        
        for (int i = 0; i < num_frames_; i += batch_size) {
            int start = i;
            int end = std::min(i + batch_size, num_frames_);
            int batch_frames = end - start;
            
            torch::Tensor input = torch::zeros({1, batch_frames, height_, width_, 3}, torch::kUInt8);
            
            for (int t = 0; t < batch_frames; ++t) {
                cv::Mat frame = cv::imread(image_files[start + t]);
                if (frame.empty()) continue;
                
                cv::resize(frame, frame, cv::Size(width_, height_));
                cv::cvtColor(frame, frame, cv::COLOR_BGR2RGB);
                
                for (int h = 0; h < height_; ++h) {
                    for (int w = 0; w < width_; ++w) {
                        cv::Vec3b pixel = frame.at<cv::Vec3b>(h, w);
                        input[0][t][h][w][0] = pixel[0];
                        input[0][t][h][w][1] = pixel[1];
                        input[0][t][h][w][2] = pixel[2];
                    }
                }
            }
            
            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(input);
            
            auto outputs = module_.forward(inputs);
            auto output_tuple = outputs.toTuple();
            
            torch::Tensor single = output_tuple->elements()[0].toTensor();
            torch::Tensor many = output_tuple->elements()[1].toTensor();
            
            single = torch::sigmoid(single);
            many = torch::sigmoid(many);
            
            auto single_cpu = single.squeeze().cpu().contiguous();
            auto many_cpu = many.squeeze().cpu().contiguous();
            
            float* single_ptr = single_cpu.data_ptr<float>();
            float* many_ptr = many_cpu.data_ptr<float>();
            
            for (int j = 0; j < batch_frames; ++j) {
                all_single_.push_back(single_ptr[j]);
                all_many_.push_back(many_ptr[j]);
            }
        }
    }
    
    std::vector<std::pair<int, int>> getScenes(float threshold) {
        std::vector<std::pair<int, int>> scenes;
        if (all_single_.empty()) return scenes;
        
        int scene_start = 0;
        bool in_scene = false;
        
        for (size_t i = 0; i < all_single_.size(); ++i) {
            if (all_single_[i] >= threshold && !in_scene) {
                scene_start = (int)i;
                in_scene = true;
            } else if (all_single_[i] < threshold && in_scene) {
                scenes.push_back({scene_start, (int)i - 1});
                in_scene = false;
            }
        }
        
        if (in_scene) {
            scenes.push_back({scene_start, (int)all_single_.size() - 1});
        }
        
        return scenes;
    }
};

extern "C" {

TRANSNET_API void* transnet_create(void) {
    TransNetImpl* impl = new TransNetImpl();
    if (!impl->loadModule()) {
        delete impl;
        return nullptr;
    }
    return impl;
}

TRANSNET_API void transnet_destroy(void* handle) {
    if (handle) {
        delete static_cast<TransNetImpl*>(handle);
    }
}

TRANSNET_API int32_t transnet_load_video(void* handle, const char* video_path) {
    if (!handle || !video_path) return -1;
    TransNetImpl* impl = static_cast<TransNetImpl*>(handle);
    impl->video_path_ = video_path;
    impl->use_folder_ = false;
    return 0;
}

TRANSNET_API int32_t transnet_load_folder(void* handle, const char* folder_path) {
    if (!handle || !folder_path) return -1;
    TransNetImpl* impl = static_cast<TransNetImpl*>(handle);
    impl->folder_path_ = folder_path;
    impl->use_folder_ = true;
    return 0;
}

TRANSNET_API void transnet_set_num_threads(void* handle, int32_t num_threads) {
    if (!handle) return;
    TransNetImpl* impl = static_cast<TransNetImpl*>(handle);
    impl->num_threads_ = num_threads > 0 ? num_threads : 1;
}

TRANSNET_API int32_t transnet_run_inference(void* handle) {
    if (!handle) return -1;
    TransNetImpl* impl = static_cast<TransNetImpl*>(handle);
    
    try {
        if (impl->use_folder_) {
            impl->runInferenceFolder();
        } else if (impl->num_threads_ > 1) {
            impl->runInferenceMultiThread();
        } else {
            impl->runInferenceSingleThread();
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Inference error: " << e.what() << std::endl;
        return -1;
    }
}

TRANSNET_API TransNetResults transnet_get_results(void* handle) {
    TransNetResults results = {0, nullptr, nullptr};
    if (!handle) return results;
    
    TransNetImpl* impl = static_cast<TransNetImpl*>(handle);
    if (impl->all_single_.empty()) return results;
    
    results.num_frames = (int32_t)impl->num_frames_;
    results.single_predictions = impl->all_single_.data();
    results.many_predictions = impl->all_many_.data();
    
    return results;
}

TRANSNET_API void transnet_free_results(TransNetResults results) {
}

TRANSNET_API TransNetScenes transnet_get_scenes(void* handle, float threshold) {
    TransNetScenes scenes = {0, nullptr};
    if (!handle) return scenes;
    
    TransNetImpl* impl = static_cast<TransNetImpl*>(handle);
    auto scene_pairs = impl->getScenes(threshold);
    
    if (scene_pairs.empty()) return scenes;
    
    scenes.num_scenes = (int32_t)scene_pairs.size();
    scenes.scenes = new TransNetScene[scene_pairs.size()];
    
    for (size_t i = 0; i < scene_pairs.size(); ++i) {
        scenes.scenes[i].scene_start = scene_pairs[i].first;
        scenes.scenes[i].scene_end = scene_pairs[i].second;
    }
    
    return scenes;
}

TRANSNET_API void transnet_free_scenes(TransNetScenes scenes) {
    if (scenes.scenes) {
        delete[] scenes.scenes;
    }
}

TRANSNET_API int32_t transnet_save_results(void* handle, const char* output_dir) {
    if (!handle || !output_dir) return -1;
    TransNetImpl* impl = static_cast<TransNetImpl*>(handle);
    
    std::string pred_path = std::string(output_dir) + "/predictions.txt";
    std::ofstream pred_file(pred_path);
    if (!pred_file.is_open()) return -1;
    
    for (size_t i = 0; i < impl->all_single_.size(); ++i) {
        pred_file << impl->all_single_[i] << " " << impl->all_many_[i] << std::endl;
    }
    pred_file.close();
    
    auto scenes = impl->getScenes(0.5f);
    std::string scenes_path = std::string(output_dir) + "/scenes.txt";
    std::ofstream scenes_file(scenes_path);
    if (!scenes_file.is_open()) return -1;
    
    for (const auto& scene : scenes) {
        scenes_file << scene.first << " " << scene.second << std::endl;
    }
    scenes_file.close();
    
    return 0;
}

TRANSNET_API int32_t transnet_save_predictions(void* handle, const char* file_path) {
    if (!handle || !file_path) return -1;
    TransNetImpl* impl = static_cast<TransNetImpl*>(handle);
    
    std::ofstream file(file_path);
    if (!file.is_open()) return -1;
    
    for (size_t i = 0; i < impl->all_single_.size(); ++i) {
        file << impl->all_single_[i] << " " << impl->all_many_[i] << std::endl;
    }
    file.close();
    
    return 0;
}

TRANSNET_API int32_t transnet_save_scenes(void* handle, const char* file_path, float threshold) {
    if (!handle || !file_path) return -1;
    TransNetImpl* impl = static_cast<TransNetImpl*>(handle);
    
    std::ofstream file(file_path);
    if (!file.is_open()) return -1;
    
    auto scenes = impl->getScenes(threshold);
    for (const auto& scene : scenes) {
        file << scene.first << " " << scene.second << std::endl;
    }
    file.close();
    
    return 0;
}

TRANSNET_API int32_t transnet_get_num_frames(void* handle) {
    if (!handle) return -1;
    TransNetImpl* impl = static_cast<TransNetImpl*>(handle);
    return impl->num_frames_;
}

}