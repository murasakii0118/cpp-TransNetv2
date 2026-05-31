#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <sstream>
#include <filesystem>
#include <iomanip>
#include <thread>
#include <mutex>
#include <atomic>

struct Scene {
    int start_frame;
    int end_frame;
};

std::vector<Scene> load_scenes(const std::string& scenes_path) {
    std::vector<Scene> scenes;
    std::ifstream file(scenes_path);
    if (!file.is_open()) {
        std::cerr << "Error: Cannot open scenes file: " << scenes_path << std::endl;
        return scenes;
    }

    std::string line;
    while (std::getline(file, line)) {
        std::istringstream iss(line);
        Scene scene;
        if (iss >> scene.start_frame >> scene.end_frame) {
            scenes.push_back(scene);
        }
    }
    file.close();
    return scenes;
}

bool write_segment(const std::string& input_video, const std::string& output_path,
                   int start_frame, int end_frame, double fps, int width, int height) {
    cv::VideoCapture cap(input_video);
    if (!cap.isOpened()) {
        std::cerr << "Error: Cannot open input video: " << input_video << std::endl;
        return false;
    }

    cap.set(cv::CAP_PROP_POS_FRAMES, start_frame);

    int fourcc = cv::VideoWriter::fourcc('a', 'v', 'c', '1');

    cv::VideoWriter writer;
    writer.open(output_path, fourcc, fps, cv::Size(width, height));
    if (!writer.isOpened()) {
        std::cerr << "Error: Cannot create output video: " << output_path << std::endl;
        cap.release();
        return false;
    }

    for (int frame_num = start_frame; frame_num <= end_frame; ++frame_num) {
        cv::Mat frame;
        cap >> frame;
        if (frame.empty()) break;
        writer.write(frame);
    }

    cap.release();
    writer.release();
    return true;
}

struct Task {
    size_t index;
    Scene scene;
    std::string output_path;
};

std::mutex print_mutex;
std::atomic<int> success_count;
std::atomic<int> completed_count;

void worker(const std::string& input_video, const std::vector<Task>& tasks,
            double fps, int width, int height, int total_tasks) {
    for (const auto& task : tasks) {
        std::cout << "Thread " << std::this_thread::get_id() << " writing scene "
                  << task.index << ": frames "
                  << task.scene.start_frame << "-" << task.scene.end_frame
                  << " -> " << task.output_path << " ... ";

        if (write_segment(input_video, task.output_path,
                         task.scene.start_frame, task.scene.end_frame,
                         fps, width, height)) {
            std::cout << "OK" << std::endl;
            success_count++;
        } else {
            std::cout << "FAILED" << std::endl;
        }

        completed_count++;
        int progress = (completed_count * 100) / total_tasks;
        std::cout << "Progress: " << progress << "% (" << completed_count << "/" << total_tasks << ")" << std::endl;
    }
}

int main(int argc, char* argv[]) {
    if (argc < 3 || argc > 4) {
        std::cerr << "Usage: " << argv[0] << " <video_path> <scenes_txt> [output_dir]" << std::endl;
        std::cerr << "  video_path: Path to input video file" << std::endl;
        std::cerr << "  scenes_txt: Path to scenes.txt file" << std::endl;
        std::cerr << "  output_dir: Output directory (default: ./segments)" << std::endl;
        return 1;
    }

    std::string video_path = argv[1];
    std::string scenes_path = argv[2];
    std::string output_dir = (argc == 4) ? argv[3] : "./segments";

    std::vector<Scene> scenes = load_scenes(scenes_path);
    if (scenes.empty()) {
        std::cerr << "Error: No scenes loaded from " << scenes_path << std::endl;
        return 1;
    }

    std::filesystem::create_directories(output_dir);

    cv::VideoCapture cap(video_path);
    if (!cap.isOpened()) {
        std::cerr << "Error: Cannot open video file: " << video_path << std::endl;
        return 1;
    }

    int frame_count = (int)cap.get(cv::CAP_PROP_FRAME_COUNT);
    double fps = cap.get(cv::CAP_PROP_FPS);
    int width = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH);
    int height = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);

    std::cout << "Video info:" << std::endl;
    std::cout << "  Frames: " << frame_count << std::endl;
    std::cout << "  FPS: " << fps << std::endl;
    std::cout << "  Resolution: " << width << "x" << height << std::endl;
    std::cout << "  Scenes: " << scenes.size() << std::endl;
    std::cout << "Output directory: " << output_dir << std::endl;

    cap.release();

    std::string video_basename = std::filesystem::path(video_path).stem().string();

    const int num_threads = 4;
    std::vector<Task> all_tasks;
    all_tasks.reserve(scenes.size());

    for (size_t i = 0; i < scenes.size(); ++i) {
        const Scene& scene = scenes[i];

        if (scene.start_frame < 0 || scene.end_frame >= frame_count ||
            scene.start_frame > scene.end_frame) {
            std::cerr << "Warning: Invalid scene " << i << " ("
                      << scene.start_frame << "-" << scene.end_frame
                      << "), skipping..." << std::endl;
            continue;
        }

        std::ostringstream filename;
        filename << "scene_" << std::setfill('0') << std::setw(4) << i
                 << "_" << scene.start_frame << "_" << scene.end_frame
                 << "_" << video_basename << ".mp4";

        std::string output_path = (std::filesystem::path(output_dir) / filename.str()).string();

        all_tasks.push_back({i, scene, output_path});
    }

    int total_tasks = (int)all_tasks.size();
    std::cout << "\nStarting " << num_threads << " threads to process "
              << total_tasks << " scenes..." << std::endl;

    std::vector<std::vector<Task>> task_chunks(num_threads);
    for (int i = 0; i < total_tasks; ++i) {
        task_chunks[i % num_threads].push_back(all_tasks[i]);
    }

    success_count = 0;
    completed_count = 0;

    std::vector<std::thread> threads;
    for (int t = 0; t < num_threads; ++t) {
        threads.emplace_back(worker, std::ref(video_path), std::ref(task_chunks[t]),
                           fps, width, height, total_tasks);
    }

    for (auto& thread : threads) {
        thread.join();
    }

    std::cout << "\nCompleted: " << success_count << "/" << total_tasks
              << " scenes written to " << output_dir << std::endl;

    return (success_count == total_tasks) ? 0 : 1;
}