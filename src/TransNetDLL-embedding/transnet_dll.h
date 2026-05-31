#pragma once

#ifdef TRANSNETDLL_EXPORTS
#define TRANSNET_API __declspec(dllexport)
#else
#define TRANSNET_API __declspec(dllimport)
#endif

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t num_frames;
    float* single_predictions;
    float* many_predictions;
} TransNetResults;

typedef struct {
    int32_t scene_start;
    int32_t scene_end;
} TransNetScene;

typedef struct {
    int32_t num_scenes;
    TransNetScene* scenes;
} TransNetScenes;

TRANSNET_API void* transnet_create(void);

TRANSNET_API void transnet_destroy(void* handle);

TRANSNET_API int32_t transnet_load_video(void* handle, const char* video_path);

TRANSNET_API int32_t transnet_load_folder(void* handle, const char* folder_path);

TRANSNET_API void transnet_set_num_threads(void* handle, int32_t num_threads);

TRANSNET_API int32_t transnet_run_inference(void* handle);

TRANSNET_API TransNetResults transnet_get_results(void* handle);

TRANSNET_API void transnet_free_results(TransNetResults results);

TRANSNET_API TransNetScenes transnet_get_scenes(void* handle, float threshold);

TRANSNET_API void transnet_free_scenes(TransNetScenes scenes);

TRANSNET_API int32_t transnet_save_results(void* handle, const char* output_dir);

TRANSNET_API int32_t transnet_save_predictions(void* handle, const char* file_path);

TRANSNET_API int32_t transnet_save_scenes(void* handle, const char* file_path, float threshold);

TRANSNET_API int32_t transnet_get_num_frames(void* handle);

#ifdef __cplusplus
}
#endif