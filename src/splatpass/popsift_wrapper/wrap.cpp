// The few calls of PopSift that SplatPass needs, as a C library for ctypes.
// One detector per process; the calls are not thread safe.
#include <popsift/features.h>
#include <popsift/popsift.h>
#include <popsift/sift_conf.h>

#include <cstring>
#include <exception>
#include <memory>
#include <string>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif

static std::unique_ptr<PopSift> detector;
static std::unique_ptr<popsift::FeaturesHost> found;
static std::string last_error;

static int fail(const char* reason)
{
    last_error = reason;
    return -1;
}

EXPORT const char* sp_error()
{
    return last_error.c_str();
}

// `downsampling` is -1 to look for features in the picture at twice its size, 0 at its own size.
EXPORT int sp_start(float downsampling)
{
    try {
        popsift::Config config;
        config.setMode(popsift::Config::VLFeat);
        config.setGaussMode(popsift::Config::VLFeat_Compute);
        config.setDescMode(popsift::Config::VLFeat_Desc);
        config.setNormMode(popsift::Config::RootSift);
        config.setNormalizationMultiplier(9);
        config.setDownsampling(downsampling);
        detector = std::make_unique<PopSift>(config, popsift::Config::ExtractingMode, PopSift::FloatImages);
        return 0;
    }
    catch (const std::exception& error) {
        return fail(error.what());
    }
}

// Finds the features of a grey picture with values from 0 to 1. Returns how many there are,
// counting a point once per orientation.
EXPORT int sp_extract(int width, int height, const float* image)
{
    try {
        std::unique_ptr<SiftJob> job(detector->enqueue(width, height, image));
        if (!job) {
            return fail("PopSift refused the picture");
        }
        found.reset(job->getHost());
        int count = 0;
        for (const auto& feature : *found) {
            count += feature.num_ori;
        }
        return count;
    }
    catch (const std::exception& error) {
        return fail(error.what());
    }
}

// Writes the last result: x, y and scale (count x 3), and the descriptors (count x 128).
EXPORT void sp_copy(float* points, float* descriptors)
{
    for (const auto& feature : *found) {
        for (int orientation = 0; orientation < feature.num_ori; ++orientation) {
            *points++ = feature.xpos;
            *points++ = feature.ypos;
            *points++ = feature.sigma;
            std::memcpy(descriptors, feature.desc[orientation], 128 * sizeof(float));
            descriptors += 128;
        }
    }
    found.reset();
}

EXPORT void sp_stop()
{
    found.reset();
    detector.reset();
}
