#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <d3d11_4.h>
#include <wrl/client.h>

namespace ac_win {

class GpuTextureReader {
public:
    GpuTextureReader() = default;
    ~GpuTextureReader() = default;

    // Reads a shared RGBA8 UNORM texture into tightly packed RGB8 bytes (width * height * 3).
    bool read_rgba_as_rgb8(
        uint64_t shared_handle,
        uint32_t producer_pid,
        uint32_t& out_width,
        uint32_t& out_height,
        std::vector<uint8_t>& out_rgb,
        std::string* err = nullptr);

    // Reads a shared R32_FLOAT texture into tightly packed float meters (width * height).
    bool read_r32f_depth(
        uint64_t shared_handle,
        uint32_t producer_pid,
        uint32_t& out_width,
        uint32_t& out_height,
        std::vector<float>& out_depth_m,
        std::string* err = nullptr);

    // Encode RGB8 image (optionally downsampled 2x) to JPEG bytes via Windows Imaging Component (WIC).
    static bool encode_rgb8_to_jpeg(
        const uint8_t* rgb,
        uint32_t width,
        uint32_t height,
        bool half_size,
        float quality,
        std::vector<uint8_t>& out_jpeg,
        std::string* err = nullptr);

private:
    struct CachedTexture {
        Microsoft::WRL::ComPtr<ID3D11Texture2D> source;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> staging;
        D3D11_TEXTURE2D_DESC desc{};
    };

    bool ensure_device(std::string* err);
    CachedTexture* open_shared(uint64_t handle_val, uint32_t producer_pid, std::string* err);

    Microsoft::WRL::ComPtr<ID3D11Device5> device_;
    Microsoft::WRL::ComPtr<ID3D11DeviceContext> context_;
    std::unordered_map<uint64_t, CachedTexture> cache_;
};

}  // namespace ac_win
