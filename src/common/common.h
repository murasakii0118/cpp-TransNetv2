#pragma once
#include <torch/script.h>
#include <torch/torch.h>
#include <vector>
#include <string>
#include <cstdint>

struct ThreadResult {
    int start_frame;
    std::vector<float> single_preds;
    std::vector<float> many_preds;
};

std::vector<int> get_scenes(const std::vector<float>& preds, float thresh = 0.5f);

void process_segment(const std::string& video_path, int start_frame, int end_frame,
                    torch::jit::script::Module& module,
                    ThreadResult& result, int width, int height);

void save_results(const std::string& output_dir, const std::vector<float>& all_single,
                  const std::vector<float>& all_many, int num_frames);