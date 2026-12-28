// test_mf_movie_position — sceAvPlayer's file path on Media Foundation: moving to a position,
// opening media that the caller holds in memory, and looking at the next frame without taking it.
//
// Every frame is identified by its own picture (a hash) and its time, so a seek that only relabels
// frames, or that shows the key frame before the requested one, is seen.
#include "media_foundation_backend.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <thread>
#include <vector>

using namespace prosper::video;

namespace {

struct Seen {
    uint64_t pts_us = 0;
    uint64_t hash = 0;
    bool operator==(const Seen&) const = default;
};

uint64_t hash_frame(const VideoFrame& frame) {
    uint64_t hash = 14695981039346656037ull;
    const auto add = [&](const uint8_t* rows, uint32_t stride, uint32_t count) {
        for (uint32_t y = 0; y < count; ++y)
            for (uint32_t x = 0; x < frame.width; ++x)
                hash = (hash ^ rows[static_cast<size_t>(y) * stride + x]) * 1099511628211ull;
    };
    add(frame.y, frame.y_stride, frame.height);
    add(frame.uv, frame.uv_stride, (frame.height + 1) / 2);
    return hash;
}

class MfMoviePosition : public testing::Test {
protected:
    void SetUp() override {
        _putenv("PROSPER_AVP_ALLOW_SOFTWARE=1");
        ASSERT_TRUE(install_media_foundation_backend());
        movie = backend();
        id = movie->open(PROSPER_TEST_H264_AAC_ASSET);
        ASSERT_GE(id, 0) << "Windows' own H.264 decoder opens the committed movie";
    }
    void TearDown() override {
        if (movie && id >= 0) movie->close(id);
        uninstall_media_foundation_backend();
    }

    // The next frame, or false at the end of the movie (or after ten seconds without either).
    bool next(int stream, Seen& out) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (std::chrono::steady_clock::now() < deadline) {
            VideoFrame frame;
            if (movie->next_video(stream, frame)) {
                out = {frame.pts_us, hash_frame(frame)};
                return true;
            }
            if (movie->eof(stream)) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        ADD_FAILURE() << "neither a frame nor the end of the movie within ten seconds";
        return false;
    }
    std::vector<Seen> rest(int stream) {
        std::vector<Seen> frames;
        for (Seen seen; next(stream, seen);) frames.push_back(seen);
        return frames;
    }

    VideoBackend* movie = nullptr;
    int id = -1;
};

TEST_F(MfMoviePosition, AFinishedMovieIsRewoundAndPlaysTheSameFramesAgain) {
    const std::vector<Seen> first = rest(id);
    ASSERT_GE(first.size(), 10u);
    ASSERT_NE(first.front().hash, first.back().hash) << "the movie's frames differ";
    EXPECT_TRUE(movie->eof(id));
    ASSERT_TRUE(movie->seek(id, 0));
    EXPECT_FALSE(movie->eof(id)) << "a rewound movie is not at its end";
    EXPECT_EQ(rest(id), first);
}

TEST_F(MfMoviePosition, ASeekStartsAtTheRequestedFrameAndNotAtTheKeyFrameBeforeIt) {
    const std::vector<Seen> all = rest(id);
    ASSERT_GE(all.size(), 10u);
    const size_t wanted = all.size() / 2 + 1;
    ASSERT_TRUE(movie->seek(id, all[wanted].pts_us));
    EXPECT_EQ(rest(id), std::vector<Seen>(all.begin() + wanted, all.end()));
}

TEST_F(MfMoviePosition, ASeekInTheMiddleDropsWhatWasAlreadyDecoded) {
    Seen first;
    ASSERT_TRUE(next(id, first));
    // Wait until the worker has filled its queue and sleeps: it has to wake up for the seek.
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    ASSERT_GT(movie->video_queue_depth(id), 0);
    ASSERT_TRUE(movie->seek(id, 0));
    Seen again;
    ASSERT_TRUE(next(id, again));
    EXPECT_EQ(again, first);
}

TEST_F(MfMoviePosition, LookingAtTheNextFrameDoesNotTakeIt) {
    VideoFrame peeked;
    ASSERT_TRUE(movie->can_peek_video());
    for (int i = 0; i < 5000 && !movie->peek_video(id, peeked); ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ASSERT_NE(peeked.y, nullptr);
    const Seen looked{peeked.pts_us, hash_frame(peeked)};
    Seen taken;
    ASSERT_TRUE(next(id, taken));
    EXPECT_EQ(taken, looked);
}

TEST_F(MfMoviePosition, AMovieInMemoryPlaysLikeTheFileAndCanBeRewound) {
    std::ifstream file(PROSPER_TEST_H264_AAC_ASSET, std::ios::binary);
    std::vector<char> bytes{std::istreambuf_iterator<char>(file), {}};
    ASSERT_FALSE(bytes.empty());
    const int memory = movie->open_memory(
        "movie.mp4", reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
    ASSERT_GE(memory, 0);
    std::fill(bytes.begin(), bytes.end(), '\0');  // the backend has its own copy
    const std::vector<Seen> all = rest(id);
    EXPECT_EQ(rest(memory), all);
    EXPECT_TRUE(movie->seek(memory, 0));
    EXPECT_EQ(rest(memory), all);
    movie->close(memory);
    const uint8_t garbage[64] = {1, 2, 3};
    EXPECT_LT(movie->open_memory("garbage.mp4", garbage, sizeof garbage), 0);
}

// A title that asks for sound only, as Unity's player does until the sound moves on. The full picture
// queue must not stop the worker that also fills the sound queue.
TEST_F(MfMoviePosition, SoundKeepsComingWhenNobodyTakesPictures) {
    StreamInfo info;
    ASSERT_TRUE(movie->info(id, info));
    ASSERT_TRUE(info.has_audio);
    uint64_t samples = 0;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (samples < info.audio_rate * 9ull / 10 && std::chrono::steady_clock::now() < deadline) {
        AudioFrame sound;
        if (movie->next_audio(id, sound))
            samples += sound.samples;
        else
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    EXPECT_GE(samples, info.audio_rate * 9ull / 10) << "the movie is one second long";
}

// The other half: without a waiting listener, no picture may be thrown away.
TEST_F(MfMoviePosition, NoPictureIsLostWhenNobodyTakesSound) {
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const std::vector<Seen> late = rest(id);
    ASSERT_TRUE(movie->seek(id, 0));
    EXPECT_EQ(rest(id), late);
    StreamInfo info;
    ASSERT_TRUE(movie->info(id, info));
    EXPECT_GE(late.size() + 1, static_cast<size_t>(info.fps * info.duration_us / 1e6f));
}

TEST_F(MfMoviePosition, APositionPastTheEndIsRefusedAndNothingIsLost) {
    Seen first;
    ASSERT_TRUE(next(id, first));
    StreamInfo info;
    ASSERT_TRUE(movie->info(id, info));
    std::this_thread::sleep_for(std::chrono::milliseconds(300));   // the worker holds a frame now
    EXPECT_FALSE(movie->seek(id, info.duration_us + 1'000'000));
    std::vector<Seen> all{first};
    for (const Seen& seen : rest(id)) all.push_back(seen);
    ASSERT_TRUE(movie->seek(id, 0));
    EXPECT_EQ(rest(id), all);
}

// 126x94 pictures lie in surfaces of 128x96, so the colour rows start after row 96, not after row 94.
// The expected hash is of the first picture as FFmpeg decodes it; H.264 decoding is exact.
TEST_F(MfMoviePosition, APictureSmallerThanItsSurfaceKeepsItsColoursInPlace) {
    const int cropped = movie->open(PROSPER_TEST_H264_CROP_ASSET);
    ASSERT_GE(cropped, 0);
    StreamInfo info;
    ASSERT_TRUE(movie->info(cropped, info));
    EXPECT_EQ(info.width, 126u);
    EXPECT_EQ(info.height, 94u);
    EXPECT_FLOAT_EQ(info.pixel_aspect, 1.0f);
    Seen first;
    ASSERT_TRUE(next(cropped, first));
    EXPECT_EQ(first.hash, 10531053426502057630ull);
    movie->close(cropped);
}

TEST_F(MfMoviePosition, AClosedMovieCannotBeMoved) {
    const int closed = id;
    movie->close(id);
    id = -1;
    EXPECT_FALSE(movie->seek(closed, 0));
}

}  // namespace
