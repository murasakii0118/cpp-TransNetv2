#include <windows.h>
#include <iostream>
#include <string>
#include <vector>

typedef void* (*transnet_create_func)();
typedef void (*transnet_destroy_func)(void*);
typedef int32_t (*transnet_load_model_func)(void*, const char*);
typedef int32_t (*transnet_load_video_func)(void*, const char*);
typedef void (*transnet_set_num_threads_func)(void*, int32_t);
typedef int32_t (*transnet_run_inference_func)(void*);
typedef int32_t (*transnet_save_results_func)(void*, const char*);

struct TransNetFunctions {
    transnet_create_func create;
    transnet_destroy_func destroy;
    transnet_load_model_func load_model;
    transnet_load_video_func load_video;
    transnet_set_num_threads_func set_num_threads;
    transnet_run_inference_func run_inference;
    transnet_save_results_func save_results;
};

bool loadTransNetDLL(const std::string& dll_path, TransNetFunctions& funcs) {
    HMODULE hDLL = LoadLibraryA(dll_path.c_str());
    if (!hDLL) {
        std::cerr << "Failed to load DLL: " << dll_path << std::endl;
        return false;
    }

    funcs.create = (transnet_create_func)GetProcAddress(hDLL, "transnet_create");
    funcs.destroy = (transnet_destroy_func)GetProcAddress(hDLL, "transnet_destroy");
    funcs.load_model = (transnet_load_model_func)GetProcAddress(hDLL, "transnet_load_model");
    funcs.load_video = (transnet_load_video_func)GetProcAddress(hDLL, "transnet_load_video");
    funcs.set_num_threads = (transnet_set_num_threads_func)GetProcAddress(hDLL, "transnet_set_num_threads");
    funcs.run_inference = (transnet_run_inference_func)GetProcAddress(hDLL, "transnet_run_inference");
    funcs.save_results = (transnet_save_results_func)GetProcAddress(hDLL, "transnet_save_results");

    if (!funcs.create || !funcs.destroy || !funcs.load_model || !funcs.load_video ||
        !funcs.set_num_threads || !funcs.run_inference || !funcs.save_results) {
        std::cerr << "Failed to load functions from DLL" << std::endl;
        FreeLibrary(hDLL);
        return false;
    }

    return true;
}

void testTransNetDLL(const std::string& dll_name, const std::string& dll_path,
                     const std::string& video_path, const std::string& output_dir,
                     bool use_default_model = true, const std::string& model_path = "") {
    std::cout << "Testing " << dll_name << "..." << std::endl;
    
    TransNetFunctions funcs;
    if (!loadTransNetDLL(dll_path, funcs)) {
        return;
    }

    void* handle = funcs.create();
    if (!handle) {
        std::cerr << "Failed to create handle" << std::endl;
        return;
    }

    funcs.set_num_threads(handle, 4);

    if (use_default_model) {
        std::cout << "Loading default model..." << std::endl;
        if (!funcs.load_model(handle, nullptr)) {
            std::cerr << "Failed to load default model" << std::endl;
            funcs.destroy(handle);
            return;
        }
    } else {
        std::cout << "Loading model from: " << model_path << std::endl;
        if (!funcs.load_model(handle, model_path.c_str())) {
            std::cerr << "Failed to load model" << std::endl;
            funcs.destroy(handle);
            return;
        }
    }

    std::cout << "Loading video: " << video_path << std::endl;
    if (!funcs.load_video(handle, video_path.c_str())) {
        std::cerr << "Failed to load video" << std::endl;
        funcs.destroy(handle);
        return;
    }

    std::cout << "Running inference..." << std::endl;
    if (!funcs.run_inference(handle)) {
        std::cerr << "Failed to run inference" << std::endl;
        funcs.destroy(handle);
        return;
    }

    std::cout << "Saving results to: " << output_dir << std::endl;
    if (!funcs.save_results(handle, output_dir.c_str())) {
        std::cerr << "Failed to save results" << std::endl;
        funcs.destroy(handle);
        return;
    }

    funcs.destroy(handle);
    std::cout << dll_name << " test completed successfully!" << std::endl << std::endl;
}

int main(int argc, char* argv[]) {
    std::cout << "TransNet DLL Tester" << std::endl;
    std::cout << "=========================" << std::endl << std::endl;

    std::string video_path = "../example/video.mp4";
    std::string output_dir1 = "../test_output_transnetdll";
    std::string output_dir2 = "../test_output_transnetdll_emb";

    if (argc > 1) {
        video_path = argv[1];
    }

    // Test TransNetDLL (external model)
    testTransNetDLL("TransNetDLL", "../install/TransNetDLL.dll",
                   video_path, output_dir1, true);

    // Test TransNetDLL-embedding (embedded model)
    testTransNetDLL("TransNetDLL-embedding", "../install/TransNetDLL-embedding.dll",
                   video_path, output_dir2, false);

    std::cout << "All tests completed!" << std::endl;
    return 0;
}
