#include "gpu_texture_reader.hpp"
#include <algorithm>
#include <cstring>
#include <dxgi1_4.h>
#include <objbase.h>
#include <wincodec.h>

namespace ac_win {
using Microsoft::WRL::ComPtr;

bool GpuTextureReader::ensure_device(std::string* err) {
    if (device_ && context_) return true;
    ComPtr<ID3D11Device> dev;
    ComPtr<ID3D11DeviceContext> ctx;
    const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
    HRESULT hr = D3D11CreateDevice(
        nullptr,
        D3D_DRIVER_TYPE_HARDWARE,
        nullptr,
        0,
        levels,
        2,
        D3D11_SDK_VERSION,
        &dev,
        nullptr,
        &ctx);
    if (FAILED(hr)) {
        if (err) *err = "D3D11CreateDevice failed: HRESULT=" + std::to_string(hr);
        return false;
    }
    hr = dev.As(&device_);
    if (FAILED(hr)) {
        if (err) *err = "QueryInterface ID3D11Device5 failed";
        return false;
    }
    context_ = ctx;
    return true;
}

GpuTextureReader::CachedTexture* GpuTextureReader::open_shared(
    uint64_t handle_val, uint32_t producer_pid, std::string* err) {
    if (handle_val == 0) return nullptr;
    auto it = cache_.find(handle_val);
    if (it != cache_.end() && it->second.source && it->second.staging) {
        return &it->second;
    }
    if (!ensure_device(err)) return nullptr;

    CachedTexture entry{};
    HANDLE raw_h = reinterpret_cast<HANDLE>(static_cast<uintptr_t>(handle_val));

    // CSP render.TextureFlags.Shared creates legacy D3D11_RESOURCE_MISC_SHARED handles (OpenSharedResource).
    HRESULT hr = device_->OpenSharedResource(raw_h, IID_PPV_ARGS(&entry.source));
    if (FAILED(hr) && producer_pid != 0) {
        // Fallback for NT shared handles (D3D11_RESOURCE_MISC_SHARED_NTHANDLE)
        HANDLE proc = OpenProcess(PROCESS_DUP_HANDLE, FALSE, producer_pid);
        if (proc) {
            HANDLE dup = nullptr;
            if (DuplicateHandle(proc, raw_h, GetCurrentProcess(), &dup, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
                hr = device_->OpenSharedResource1(dup, IID_PPV_ARGS(&entry.source));
                CloseHandle(dup);
            }
            CloseHandle(proc);
        }
    }
    if (FAILED(hr) || !entry.source) {
        if (err) *err = "OpenSharedResource failed: HRESULT=" + std::to_string(hr);
        return nullptr;
    }

    entry.source->GetDesc(&entry.desc);
    D3D11_TEXTURE2D_DESC staging_desc = entry.desc;
    staging_desc.Usage = D3D11_USAGE_STAGING;
    staging_desc.BindFlags = 0;
    staging_desc.MiscFlags = 0;
    staging_desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    staging_desc.MipLevels = 1;
    staging_desc.ArraySize = 1;
    staging_desc.SampleDesc.Count = 1;
    staging_desc.SampleDesc.Quality = 0;

    hr = device_->CreateTexture2D(&staging_desc, nullptr, &entry.staging);
    if (FAILED(hr)) {
        if (err) *err = "CreateTexture2D staging failed: HRESULT=" + std::to_string(hr);
        return nullptr;
    }

    // Keep cache bounded if cameras are reconfigured
    if (cache_.size() > 16) cache_.clear();
    auto [ins, _] = cache_.emplace(handle_val, std::move(entry));
    return &ins->second;
}

bool GpuTextureReader::read_rgba_as_rgb8(
    uint64_t shared_handle,
    uint32_t producer_pid,
    uint32_t& out_width,
    uint32_t& out_height,
    std::vector<uint8_t>& out_rgb,
    std::string* err) {
    CachedTexture* tex = open_shared(shared_handle, producer_pid, err);
    if (!tex) return false;
    if (tex->desc.Format != DXGI_FORMAT_R8G8B8A8_UNORM &&
        tex->desc.Format != DXGI_FORMAT_R8G8B8A8_UNORM_SRGB &&
        tex->desc.Format != DXGI_FORMAT_B8G8R8A8_UNORM) {
        if (err) *err = "Unexpected RGB texture DXGI_FORMAT=" + std::to_string(tex->desc.Format);
        return false;
    }
    const bool is_bgra = (tex->desc.Format == DXGI_FORMAT_B8G8R8A8_UNORM);
    context_->CopySubresourceRegion(tex->staging.Get(), 0, 0, 0, 0, tex->source.Get(), 0, nullptr);
    D3D11_MAPPED_SUBRESOURCE mapped{};
    HRESULT hr = context_->Map(tex->staging.Get(), 0, D3D11_MAP_READ, 0, &mapped);
    if (FAILED(hr)) {
        if (err) *err = "Map RGB staging failed: HRESULT=" + std::to_string(hr);
        return false;
    }
    out_width = tex->desc.Width;
    out_height = tex->desc.Height;
    out_rgb.resize(static_cast<size_t>(out_width) * out_height * 3);
    for (uint32_t y = 0; y < out_height; ++y) {
        const uint8_t* src = static_cast<const uint8_t*>(mapped.pData) + static_cast<size_t>(y) * mapped.RowPitch;
        uint8_t* dst = out_rgb.data() + static_cast<size_t>(y) * out_width * 3;
        if (!is_bgra) {
            for (uint32_t x = 0; x < out_width; ++x) {
                dst[x * 3 + 0] = src[x * 4 + 0];
                dst[x * 3 + 1] = src[x * 4 + 1];
                dst[x * 3 + 2] = src[x * 4 + 2];
            }
        } else {
            for (uint32_t x = 0; x < out_width; ++x) {
                dst[x * 3 + 0] = src[x * 4 + 2];
                dst[x * 3 + 1] = src[x * 4 + 1];
                dst[x * 3 + 2] = src[x * 4 + 0];
            }
        }
    }
    context_->Unmap(tex->staging.Get(), 0);
    return true;
}

bool GpuTextureReader::read_r32f_depth(
    uint64_t shared_handle,
    uint32_t producer_pid,
    uint32_t& out_width,
    uint32_t& out_height,
    std::vector<float>& out_depth_m,
    std::string* err) {
    CachedTexture* tex = open_shared(shared_handle, producer_pid, err);
    if (!tex) return false;
    if (tex->desc.Format != DXGI_FORMAT_R32_FLOAT) {
        if (err) *err = "Unexpected depth DXGI_FORMAT=" + std::to_string(tex->desc.Format);
        return false;
    }
    context_->CopySubresourceRegion(tex->staging.Get(), 0, 0, 0, 0, tex->source.Get(), 0, nullptr);
    D3D11_MAPPED_SUBRESOURCE mapped{};
    HRESULT hr = context_->Map(tex->staging.Get(), 0, D3D11_MAP_READ, 0, &mapped);
    if (FAILED(hr)) {
        if (err) *err = "Map depth staging failed: HRESULT=" + std::to_string(hr);
        return false;
    }
    out_width = tex->desc.Width;
    out_height = tex->desc.Height;
    out_depth_m.resize(static_cast<size_t>(out_width) * out_height);
    for (uint32_t y = 0; y < out_height; ++y) {
        const uint8_t* src = static_cast<const uint8_t*>(mapped.pData) + static_cast<size_t>(y) * mapped.RowPitch;
        std::memcpy(
            out_depth_m.data() + static_cast<size_t>(y) * out_width,
            src,
            static_cast<size_t>(out_width) * sizeof(float));
    }
    context_->Unmap(tex->staging.Get(), 0);
    return true;
}

bool GpuTextureReader::encode_rgb8_to_jpeg(
    const uint8_t* rgb,
    uint32_t width,
    uint32_t height,
    bool half_size,
    float quality,
    std::vector<uint8_t>& out_jpeg,
    std::string* err) {
    if (!rgb || width < 2 || height < 2) return false;

    const uint32_t dst_w = half_size ? std::max(1u, width / 2) : width;
    const uint32_t dst_h = half_size ? std::max(1u, height / 2) : height;
    std::vector<uint8_t> bgr(static_cast<size_t>(dst_w) * dst_h * 3);
    if (half_size) {
        for (uint32_t y = 0; y < dst_h; ++y) {
            const uint32_t sy = std::min(height - 1, y * 2);
            for (uint32_t x = 0; x < dst_w; ++x) {
                const uint32_t sx = std::min(width - 1, x * 2);
                const size_t si = (static_cast<size_t>(sy) * width + sx) * 3;
                const size_t di = (static_cast<size_t>(y) * dst_w + x) * 3;
                bgr[di + 0] = rgb[si + 2];
                bgr[di + 1] = rgb[si + 1];
                bgr[di + 2] = rgb[si + 0];
            }
        }
    } else {
        for (size_t i = 0, n = static_cast<size_t>(dst_w) * dst_h; i < n; ++i) {
            bgr[i * 3 + 0] = rgb[i * 3 + 2];
            bgr[i * 3 + 1] = rgb[i * 3 + 1];
            bgr[i * 3 + 2] = rgb[i * 3 + 0];
        }
    }

    thread_local bool com_init = false;
    if (!com_init) {
        CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        com_init = true;
    }

    ComPtr<IWICImagingFactory> factory;
    HRESULT hr = CoCreateInstance(
        CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory));
    if (FAILED(hr)) {
        if (err) *err = "WIC factory creation failed";
        return false;
    }
    ComPtr<IStream> stream;
    hr = CreateStreamOnHGlobal(nullptr, TRUE, &stream);
    if (FAILED(hr)) return false;

    ComPtr<IWICBitmapEncoder> encoder;
    hr = factory->CreateEncoder(GUID_ContainerFormatJpeg, nullptr, &encoder);
    if (FAILED(hr)) return false;
    hr = encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache);
    if (FAILED(hr)) return false;

    ComPtr<IWICBitmapFrameEncode> frame;
    ComPtr<IPropertyBag2> props;
    hr = encoder->CreateNewFrame(&frame, &props);
    if (FAILED(hr)) return false;

    PROPBAG2 opt{};
    opt.pstrName = const_cast<LPOLESTR>(L"ImageQuality");
    VARIANT var{};
    var.vt = VT_R4;
    var.fltVal = std::clamp(quality, 0.1f, 1.0f);
    props->Write(1, &opt, &var);

    hr = frame->Initialize(props.Get());
    if (FAILED(hr)) return false;
    hr = frame->SetSize(dst_w, dst_h);
    if (FAILED(hr)) return false;
    WICPixelFormatGUID fmt = GUID_WICPixelFormat24bppBGR;
    hr = frame->SetPixelFormat(&fmt);
    if (FAILED(hr)) return false;
    hr = frame->WritePixels(dst_h, dst_w * 3, static_cast<UINT>(bgr.size()), bgr.data());
    if (FAILED(hr)) return false;
    hr = frame->Commit();
    if (FAILED(hr)) return false;
    hr = encoder->Commit();
    if (FAILED(hr)) return false;

    STATSTG st{};
    hr = stream->Stat(&st, STATFLAG_NONAME);
    if (FAILED(hr)) return false;
    const size_t size = static_cast<size_t>(st.cbSize.QuadPart);
    out_jpeg.resize(size);
    LARGE_INTEGER zero{};
    stream->Seek(zero, STREAM_SEEK_SET, nullptr);
    ULONG read_bytes = 0;
    hr = stream->Read(out_jpeg.data(), static_cast<ULONG>(size), &read_bytes);
    if (FAILED(hr)) return false;
    out_jpeg.resize(read_bytes);
    return true;
}

}  // namespace ac_win
