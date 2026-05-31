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
    
    bool loadModuleFromFile(const std::string& model_path) {
        if (module_loaded_) return true;
        try {
            module_ = torch::jit::load(model_path);
            module_.eval();
            module_loaded_ = true;
            return true;
        } catch (const c10::Error& e) {
            std::cerr << "Error loading model: " << e.what() << std::endl;
            return false;
        }
    }
    
    bool loadModuleDefault() {
        return loadModuleFromFile("./models/transnetv2_scripted_dynamic.pt");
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
    
    bool runInference() {
        if (!module_loaded_) return false;
        
        cv::VideoCapture cap(video_path_);
        if (!cap.isOpened()) return false;
        num_frames_ = (int)cap.get(cv::CAP_PROP_FRAME_COUNT);
        cap.release();
        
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
        
        return true;
    }
    
    std::vector<int> getScenes(float threshold) {
        std::vector<int> scenes;
        scenes.push_back(0);
        for (size_t i = 0; i < all_many_.size(); ++i) {
            if (all_many_[i] >= threshold) {
                scenes.push_back((int)i + 1);
            }
        }
        return scenes;
    }
    
    bool saveResults(const std::string& output_dir) {
        try {
            std::filesystem::create_directories(output_dir);
            
            std::string pred_path = output_dir + "/predictions.txt";
            std::ofstream pred_file(pred_path);
            
            if (!pred_file.is_open()) return false;
            
            for (int i = 0; i < num_frames_; ++i) {
                pred_file << std::fixed << std::setprecision(6) 
                          << all_single_[i] << " " << all_many_[i] << "\n";
            }
            pred_file.close();
            
            std::vector<int> scenes = getScenes(0.5f);
            
            std::string scenes_path = output_dir + "/scenes.txt";
            std::ofstream scenes_file(scenes_path);
            
            if (!scenes_file.is_open()) return false;
            
            for (size_t i = 0; i < scenes.size(); ++i) {
                if (i > 0) scenes_file << "\n";
                scenes_file << scenes[i];
                if (i + 1 < scenes.size()) {
                    scenes_file << " " << scenes[i + 1] - 1;
                }
            }
            scenes_file.close();
            
            return true;
        } catch (const std::exception& e) {
            std::cerr << "Error saving results: " << e.what() << std::endl;
            return false;
        }
    }
};

extern "C" {
    
TRANSNET_API void* transnet_create(void) {
    return new TransNetImpl();
}

TRANSNET_API void transnet_destroy(void* handle) {
    if (handle) {
        delete static_cast<TransNetImpl*>(handle);
    }
}

TRANSNET_API int32_t transnet_load_model(void* handle, const char* model_path) {
    if (!handle) return 0;
    auto impl = static_cast<TransNetImpl*>(handle);
    if (model_path == nullptr || std::strlen(model_path) == 0) {
        return impl->loadModuleDefault() ? 1 : 0;
    } else {
        return impl->loadModuleFromFile(model_path) ? 1 : 0;
    }
}

TRANSNET_API int32_t transnet_load_video(void* handle, const char* video_path) {
    if (!handle) return 0;
    auto impl = static_cast<TransNetImpl*>(handle);
    impl->video_path_ = video_path;
    impl->use_folder_ = false;
    return 1;
}

TRANSNET_API int32_t transnet_load_folder(void* handle, const char* folder_path) {
    if (!handle) return 0;
    auto impl = static_cast<TransNetImpl*>(handle);
    impl->folder_path_ = folder_path;
    impl->use_folder_ = true;
    return 1;
}

TRANSNET_API void transnet_set_num_threads(void* handle, int32_t num_threads) {
    if (!handle) return;
    auto impl = static_cast<TransNetImpl*>(handle);
    impl->num_threads_ = num_threads > 0 ? num_threads : 1;
}

TRANSNET_API int32_t transnet_run_inference(void* handle) {
    if (!handle) return 0;
    auto impl = static_cast<TransNetImpl*>(handle);
    return impl->runInference() ? 1 : 0;
}

TRANSNET_API TransNetResults transnet_get_results(void* handle) {
    TransNetResults results = {0, nullptr, nullptr};
    if (!handle) return results;
    
    auto impl = static_cast<TransNetImpl*>(handle);
    results.num_frames = impl->num_frames_;
    results.single_predictions = impl->all_single_.data();
    results.many_predictions = impl->all_many_.data();
    return results;
}

TRANSNET_API TransNetScenes transnet_get_scenes(void* handle, float threshold) {
    TransNetScenes scenes = {0, nullptr};
    if (!handle) return scenes;
    
    static std::vector<TransNetScene> scene_vec;
    auto impl = static_cast<TransNetImpl*>(handle);
    std::vector<int> raw_scenes = impl->getScenes(threshold);
    
    scene_vec.clear();
    for (size_t i = 0; i < raw_scenes.size(); ++i) {
        TransNetScene scene;
        scene.scene_start = raw_scenes[i];
        scene.scene_end = (i + 1 < raw_scenes.size()) ? raw_scenes[i + 1] - 1 : impl->num_frames_ - 1;
        scene_vec.push_back(scene);
    }
    
    scenes.num_scenes = (int32_t)scene_vec.size();
    scenes.scenes = scene_vec.data();
    return scenes;
}

TRANSNET_API int32_t transnet_save_results(void* handle, const char* output_dir) {
    if (!handle) return 0;
    auto impl = static_cast<TransNetImpl*>(handle);
    return impl->saveResults(output_dir) ? 1 : 0;
}

}
