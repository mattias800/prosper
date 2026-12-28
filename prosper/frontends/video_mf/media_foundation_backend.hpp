#pragma once

#include "hle/video/video_backend.hpp"

#include <memory>

namespace prosper::video {

// Native Windows AvPlayer backend. Media Foundation owns MP4 demux and decode; decoded samples are
// copied into bounded CPU queues so guest GetVideoData/GetAudioData calls never block in ReadSample.
// Compressed video is accepted only when Source Reader exposes a hardware video-decoder MFT. The
// diagnostic PROSPER_AVP_ALLOW_SOFTWARE=1 override is explicit and is reported in the log.
class MediaFoundationBackend final : public VideoBackend {
public:
    MediaFoundationBackend();
    ~MediaFoundationBackend() override;

    MediaFoundationBackend(const MediaFoundationBackend&) = delete;
    MediaFoundationBackend& operator=(const MediaFoundationBackend&) = delete;

    bool available() const;
    int open(const std::string& host_path) override;
    int open_memory(const std::string& debug_name, const uint8_t* data, size_t bytes) override;
    bool info(int id, StreamInfo& out) override;
    bool next_video(int id, VideoFrame& out) override;
    bool peek_video(int id, VideoFrame& out) override;
    bool can_peek_video() const override { return true; }
    int video_queue_depth(int id) override;
    bool next_audio(int id, AudioFrame& out) override;
    bool eof(int id) override;
    bool seek(int id, uint64_t position_us) override;
    void close(int id) override;

    // sceVideodec2's access-unit path (#2983). Forwarded to mf_access_unit_decoder, which drives a
    // decoder MFT directly: the guest demuxes itself, so there is no file for the Source Reader to
    // open. DXVA is requested and software is the fallback, as on Linux; AuPicture::hardware
    // reports which one a picture actually came from.
    int open_decoder(uint32_t codec) override;
    AuResult decode_au(int id, const uint8_t* au, size_t bytes,
                       uint8_t* dst, uint64_t dst_bytes, AuPicture& out) override;
    bool reset_decoder(int id) override;
    void close_decoder(int id) override;

private:
    struct Impl;
    int start(const std::shared_ptr<struct MfSession>& session);
    std::unique_ptr<Impl> impl_;
};

// Frontends call this during their post-HLE backend installation hook. It is intentionally separate
// from prosper_core so headless/core-only builds retain no Media Foundation dependency.
bool install_media_foundation_backend();
void uninstall_media_foundation_backend();

} // namespace prosper::video
