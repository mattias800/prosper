#pragma once
// H.264 SPS/VUI extraction for sceVideodec2GetPictureInfo (#2898).
//
// The Gollum/Beast Electra callers read a specific field set out of the callee-filled
// picture-info structure (eboot evidence in #2898): a frame-cropping flag with four
// offsets, an aspect-ratio flag with idc + two SAR values, and a timing-info flag with
// two 32-bit values. That is exactly the SPS VUI grammar, and every one of those values
// is present in the access-unit bytes the guest already handed us at Decode time -- so
// the fill derives from the title's own bitstream rather than inventing an ABI.
//
// Everything here is pure and host-side: no guest memory, no globals, fully unit-tested.

#include <cstddef>
#include <cstdint>

namespace prosper::h264 {

// The picture-info fields the guest reads, exactly as parsed from the stream's first
// SPS. Field names follow the H.264 spec grammar; the mapping to guest offsets lives in
// fill_picture_info() where the offset evidence is cited.
struct SpsPictureMeta {
    // What the crop offsets are measured against (7.4.2.1.1): the coded size in luma samples and
    // the two fields that fix CropUnitX/CropUnitY.
    uint32_t chroma_format_idc = 1;   // 1 (4:2:0) unless a High-family profile says otherwise
    bool frame_mbs_only = true;
    uint32_t coded_width = 0, coded_height = 0;   // PicWidthInMbs*16, FrameHeightInMbs*16
    bool crop_flag = false;
    uint32_t crop[4] = {0, 0, 0, 0};   // left, right, top, bottom (frame_crop_*_offset)
    bool ar_flag = false;
    uint8_t ar_idc = 0;
    uint16_t sar_w = 0, sar_h = 0;     // RESOLVED values (idc table applied), not raw
    bool timing_flag = false;
    uint32_t num_units_in_tick = 0, time_scale = 0;
};

// What the caller of the decoder gave with an access unit and gets back with its picture. It may be a
// pointer to memory that the caller frees then, so it goes back once, unchanged.
struct PictureTags {
    uint64_t pts = 0, dts = 0, attached = 0;
};

// Scan one Annex-B access unit for its first SPS NAL (type 7) and parse the subset of
// syntax through VUI timing info. Returns false when no parseable SPS is present (the
// caller then reports no metadata rather than zeros-that-look-parsed).
//
// Handles emulation-prevention byte removal and the High-profile scaling-list skip,
// which real movie streams carry routinely.
bool parse_first_sps(const uint8_t* au, size_t n, SpsPictureMeta* out);

// aspect_ratio_idc -> SAR per the H.264 Table E-1. Extended SAR is idc 255 (caller
// supplies w/h); unknown idcs resolve to 1:1 rather than guessing.
void resolve_sar(uint8_t idc, uint32_t ext_w, uint32_t ext_h, uint32_t* w, uint32_t* h);

// Fill the caller's picture-info buffer from parsed metadata.
//
// Offset evidence (#2898, PPSA06367 eboot; identical reads at both call sites):
//   +0x08 byte   this is a picture; +0x10/+0x18 qword its two time stamps, as the caller gave them.
//                Nobody was seen reading these: they follow the order of the decode call's input.
//   +0x20 qword  the caller's attached data (see PictureTags)
//   +0x35 byte  crop flag guarding +0x38..+0x44
//   +0x38..+0x44 dword x4  crop offsets, summed pairwise by the guest
//   +0x48 byte  aspect-ratio flag; +0x49 idc byte; +0x4a/+0x4c u16 SAR pair
//   +0x55 byte  timing flag; +0x58/+0x5c u32 num_units_in_tick / time_scale
//
// Offsets above +0x5f are unobserved and left untouched.
//
// FILLING IS TIERED by the caller's declared size, because the corpus contains a 0x58
// variant (PPSA29343) that cannot hold the timing pair: every group is written only when
// it fits completely -- the tags need 0x28 bytes, crop ends at 0x48, aspect
// ratio at 0x4e, timing at 0x60. A block smaller than the first tier is refused.
//
// CONFIDENCE: HIGH that these offsets are read at these instructions; MED on the
// left/right/top/bottom ORDER within the crop quad (the guest only sums the pairs) and
// on the SPS/VUI naming itself, which is an inference from the access pattern.
// Returns false when even the first tier does not fit (< 0x28), in which case
// the caller must not write anything.
bool fill_picture_info(const SpsPictureMeta& meta, const PictureTags& tags, void* pic_info,
                       size_t size);

// The frame-cropping rectangle in LUMA samples of the coded picture (7.4.2.1.1): the four
// frame_crop_*_offset values are in CropUnitX = SubWidthC and CropUnitY = SubHeightC *
// (2 - frame_mbs_only_flag), where 4:2:0 is (2,2), 4:2:2 is (2,1), and 4:4:4 / monochrome are
// (1,1). False when there is no crop, no coded size, or the offsets consume the whole picture.
// Exact: no rounding -- a consumer that needs an even origin (NV12 chroma pairs) rounds itself.
struct CropRect {
    uint32_t x = 0, y = 0, width = 0, height = 0;
};
bool frame_crop_rect(const SpsPictureMeta& meta, CropRect* out);

}  // namespace prosper::h264
