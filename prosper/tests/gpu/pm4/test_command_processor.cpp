// test_command_processor — validates the CommandProcessor's apply stage (src/gpu/command_processor).
// Builds a Draw Command Buffer via the real AGC Dcb functions, with a Set*RegistersIndirect packet
// pointing at a real {offset,value} array, then replays the stream into a GpuState and asserts the
// register files, index type, and draw list. Exercises decode+apply end-to-end against the real
// emitters; independent of the (SDK-gated) boot.
#include "hle/dispatch/dispatch.hpp"
#include "hle/dispatch/nid.hpp"
#include "gpu/pm4/command_processor.hpp"
#include "gpu/execute/gpu_execute.hpp"
#include "gpu/timeline/gpu_timeline.hpp"
#include "gpu/pm4/pm4_decode.hpp"
#include "gpu/pm4/pm4_registers.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>

using namespace prosper;
using namespace prosper::gpu;

static int fails = 0;
#define CHECK(c, m) do { if (!(c)) { printf("  [FAIL] %s\n", m); fails++; } \
                         else       { printf("  [ok]   %s\n", m); } } while (0)

static uint32_t PM4(uint32_t len, uint32_t op, uint32_t reason) {
    return 0xC0000000u | (((len - 2u) & 0x3fffu) << 16u) | ((op & 0xffu) << 8u) |
           ((reason & (R_NUM - 1u)) << 2u);
}

struct Dcb {   // mirror of hle_agc.cpp's AgcDcb
    uint32_t* bottom; uint32_t* top; uint32_t* cursor_up; uint32_t* cursor_down;
    void* callback; void* user_data; uint32_t reserved_dw; uint32_t pad;
};

// Fold + drain: completion writes ride the modeled pipe-drain queue (#312) and become
// guest-visible at a drain point — tests assert the guest-visible (post-drain) state.
static size_t run_cb(const uint32_t* buf, size_t dwords, GpuState& st) {
    size_t n = run_command_buffer(buf, dwords, st);
    prosper_gpu_drain_completion_writes();
    return n;
}

int main() {
    printf("== test_command_processor ==\n");
    register_builtin_hle();

    auto reset = Hle::lookup("TRO721eVt4g");   // ResetQueue
    auto idx   = Hle::lookup("GIIW2J37e70");   // SetIndexSize
    auto setcx = Hle::lookup("ZvwO9euwYzc");   // SetCxRegistersIndirect
    auto setsh = Hle::lookup("-HOOCn0JY48");   // SetShRegistersIndirect
    auto draw  = Hle::lookup("Yw0jKSqop+E");   // DrawIndexAuto
    auto instances = Hle::lookup("tSBxhAPyytQ"); // SetNumInstances
    auto dispatch = Hle::lookup("k3GhuSNmBLU"); // DispatchDirect
    auto setcx_direct = Hle::lookup("LHFXRrlTPD8"); // SetCxRegisterDirect (#395 F5)
    auto setsh_direct = Hle::lookup("pFLArOT53+w"); // SetShRegisterDirect (#395 F5)
    auto setuc_direct = Hle::lookup("w4-d0n60hdo"); // SetUcRegisterDirect (#395 F5)
    CHECK(reset && idx && setcx && setsh && draw && instances && dispatch &&
          setcx_direct && setsh_direct && setuc_direct, "AGC Dcb builders registered");
    if (!(reset && idx && setcx && setsh && draw && instances && dispatch &&
          setcx_direct && setsh_direct && setuc_direct)) { printf("== FAIL ==\n"); return 1; }

    uint32_t buffer[256];
    memset(buffer, 0, sizeof buffer);
    Dcb dcb{};
    dcb.bottom = buffer; dcb.top = buffer + 256; dcb.cursor_up = buffer; dcb.cursor_down = buffer + 256;
    auto D = (uint64_t)(uintptr_t)&dcb;

    // Real register arrays the guest would build (offset, value pairs). Their addresses go into the
    // indirect packets; the CommandProcessor reads them 1:1 (guest VA == host addr in prosper).
    ShaderReg cx_regs[3] = { {0xA318u, 0x11111111u}, {0x00C0u, 0x22222222u}, {0x02DEu, 0x33333333u} };
    ShaderReg sh_regs[2] = { {0x2C0Cu, 0xAAAAAAAAu}, {0x2C0Du, 0xBBBBBBBBu} };

    reset(D, 0x3ff, 0, 0, 0, 0);
    idx(D, 2, 0, 0, 0, 0);
    setcx(D, (uint64_t)(uintptr_t)cx_regs, 3, 0, 0, 0);
    setsh(D, (uint64_t)(uintptr_t)sh_regs, 2, 0, 0, 0);
    auto pack_reg = [](uint32_t offset, uint32_t value) {
        return (uint64_t)offset | ((uint64_t)value << 32u);
    };
    setcx_direct(D, pack_reg(0xA318u, 0xCCCCCCCCu), 0, 0, 0, 0);
    setsh_direct(D, pack_reg(0x2C0Du, 0xDDDDDDDDu), 0, 0, 0, 0);
    setuc_direct(D, pack_reg(0x0123u, 0xEEEEEEEEu), 0, 0, 0, 0);
    instances(D, 3, 0, 0, 0, 0);
    draw(D, 0x0300, 0x1122334455667788ull, 0, 0, 0);
    instances(D, 0, 0, 0, 0, 0);
    draw(D, 0x0006, 0, 0, 0, 0);

    GpuState st;
    size_t n = run_cb(buffer, 256, st);
    printf("  applied %zu packets\n", n);

    // Cx register file: the three offsets set to their values.
    CHECK(st.cx.size() == 3, "cx file has 3 registers");
    CHECK(st.cx.count(0xA318u) && st.cx[0xA318u] == 0xCCCCCCCCu,
          "direct Cx write overrides cx[0xA318]");
    CHECK(st.cx.count(0x00C0u) && st.cx[0x00C0u] == 0x22222222u, "cx[0x00C0] = 0x22222222");
    CHECK(st.cx.count(0x02DEu) && st.cx[0x02DEu] == 0x33333333u, "cx[0x02DE] = 0x33333333");

    // Sh register file: two registers; must NOT leak into cx/uc.
    CHECK(st.sh.size() == 2, "sh file has 2 registers");
    CHECK(st.sh.count(0x2C0Cu) && st.sh[0x2C0Cu] == 0xAAAAAAAAu, "sh[0x2C0C] = 0xAAAAAAAA");
    CHECK(st.sh.count(0x2C0Du) && st.sh[0x2C0Du] == 0xDDDDDDDDu,
          "direct Sh write overrides sh[0x2C0D]");
    CHECK(st.uc.size() == 1 && st.uc.count(0x0123u) && st.uc[0x0123u] == 0xEEEEEEEEu,
          "direct Uc write reaches only the user-config register file");

    CHECK(st.index_type == 2, "index_type = 2 (from SetIndexSize)");

    // Hardware ignores nonexistent register OFFSETS, but the value of an otherwise valid register
    // is not made invalid by an unrelated bad pair. In particular, a zero or >16K window scissor
    // remains a legitimate hardware write even when the same indirect array has an OOR slot.
    {
        constexpr uint32_t bad_off = 0xDEADBEEFu;
        ShaderReg malformed_bank[] = {
            {0x100u, 1u}, {0x101u, 2u}, {0x102u, 3u}, {0x103u, 4u}, {0x104u, 5u},
            {prosper::agc::Pm4::PA_SC_WINDOW_SCISSOR_BR, 0x00FAC60Au},
            {bad_off, 0xAAAAu},
            {0x110u, 6u}, {0x111u, 7u}, {0x112u, 8u}, {0x113u, 9u}, {0x114u, 10u},
        };
        uint32_t malformed_cb[32]{};
        Dcb malformed_dcb{};
        malformed_dcb.bottom = malformed_cb;
        malformed_dcb.top = malformed_cb + 32;
        malformed_dcb.cursor_up = malformed_cb;
        malformed_dcb.cursor_down = malformed_cb + 32;
        setcx((uint64_t)(uintptr_t)&malformed_dcb,
              (uint64_t)(uintptr_t)malformed_bank,
              sizeof(malformed_bank) / sizeof(malformed_bank[0]), 0, 0, 0);
        GpuState sanitized;
        run_cb(malformed_cb, 5, sanitized);
        CHECK(sanitized.cx.count(0x100u) && sanitized.cx.count(0x104u) &&
              sanitized.cx.count(0x110u) && sanitized.cx.count(0x114u),
              "malformed indirect bank preserves ordinary register writes");
        CHECK(sanitized.cx.count(prosper::agc::Pm4::PA_SC_WINDOW_SCISSOR_BR) &&
                  sanitized.cx[prosper::agc::Pm4::PA_SC_WINDOW_SCISSOR_BR] == 0x00FAC60Au,
              "unrelated bad offset does not suppress a >16K window-scissor write");

        ShaderReg zero_scissor_bank[] = {
            {prosper::agc::Pm4::PA_SC_WINDOW_SCISSOR_BR, 0x00000FACu},
            {bad_off, 0xBBBBu},
        };
        uint32_t zero_cb[8]{};
        Dcb zero_dcb{};
        zero_dcb.bottom = zero_cb;
        zero_dcb.top = zero_cb + 8;
        zero_dcb.cursor_up = zero_cb;
        zero_dcb.cursor_down = zero_cb + 8;
        setcx((uint64_t)(uintptr_t)&zero_dcb,
              (uint64_t)(uintptr_t)zero_scissor_bank,
              sizeof(zero_scissor_bank) / sizeof(zero_scissor_bank[0]), 0, 0, 0);
        GpuState zero_scissor;
        run_cb(zero_cb, 5, zero_scissor);
        CHECK(zero_scissor.cx.count(prosper::agc::Pm4::PA_SC_WINDOW_SCISSOR_BR) &&
                  zero_scissor.cx[prosper::agc::Pm4::PA_SC_WINDOW_SCISSOR_BR] == 0x00000FACu,
              "unrelated bad offset does not suppress an empty window-scissor write");

        // sceAgcBuildInterpolantMapping uses a compact virtual register bank. These entries are
        // intentional Cx writes, not the arbitrary/stale out-of-range offsets rejected above.
        ShaderReg virtual_interpolants[] = {
            {0x10000000u, 0x00000003u},
            {0x10000001u, 0x00000320u},
            {0x1000001fu, 0x00000407u},
            {0x10000020u, 0xDEADBEEFu},
        };
        uint32_t virtual_cb[8]{};
        Dcb virtual_dcb{};
        virtual_dcb.bottom = virtual_cb;
        virtual_dcb.top = virtual_cb + 8;
        virtual_dcb.cursor_up = virtual_cb;
        virtual_dcb.cursor_down = virtual_cb + 8;
        setcx((uint64_t)(uintptr_t)&virtual_dcb,
              (uint64_t)(uintptr_t)virtual_interpolants,
              sizeof(virtual_interpolants) / sizeof(virtual_interpolants[0]), 0, 0, 0);
        GpuState resolved_interpolants;
        run_cb(virtual_cb, 5, resolved_interpolants);
        CHECK(resolved_interpolants.cx.count(prosper::agc::Pm4::SPI_PS_INPUT_CNTL_0) &&
                  resolved_interpolants.cx[prosper::agc::Pm4::SPI_PS_INPUT_CNTL_0] == 0x00000003u &&
                  resolved_interpolants.cx.count(prosper::agc::Pm4::SPI_PS_INPUT_CNTL_31) &&
                  resolved_interpolants.cx[prosper::agc::Pm4::SPI_PS_INPUT_CNTL_31] == 0x00000407u,
              "Gen5 virtual interpolant bank resolves to SPI_PS_INPUT_CNTL_0..31");
        CHECK(resolved_interpolants.cx.count(prosper::agc::Pm4::SPI_PS_INPUT_CNTL_0 + 1u) &&
                  resolved_interpolants.cx[prosper::agc::Pm4::SPI_PS_INPUT_CNTL_0 + 1u] == 0x00000320u &&
                  resolved_interpolants.cx.count(0x10000020u) == 0,
              "virtual interpolant values survive resolution and the adjacent offset stays rejected");
    }

    CHECK(st.draws.size() == 2, "2 draws recorded");
    CHECK(st.draws.size() == 2 && st.draws[0].modifier == 0x1122334455667788ull,
          "DrawIndexAuto retains its ShaderDrawModifier");
    CHECK(st.draws.size() == 2 && st.draws[0].index_count == 0x0300, "draw0 index_count = 0x300");
    CHECK(st.draws.size() == 2 && st.draws[1].index_count == 0x0006, "draw1 index_count = 0x6");
    CHECK(st.draws.size() == 2 && st.draws[0].instance_count == 3 && st.draws[0].state &&
              st.draws[0].state->num_instances == 3,
          "draw0 record and snapshot retain SetNumInstances(3)");
    CHECK(st.draws.size() == 2 && st.draws[1].instance_count == 0 && st.draws[1].state &&
              st.draws[1].state->num_instances == 0,
          "draw1 retains SetNumInstances(0) as a zero-instance no-op");

    // SET_SH_REG (IT_SET_SH_REG=0x76) sets a RANGE: payload[0]=start offset, payload[1..]=consecutive
    // values. The driver uploads the whole user-data descriptor block this way, so the decode+apply MUST
    // write every value — regressing to "first register only" silently drops the shaders' V#/T# SGPRs.
    {
        // Build a type-3 SET_SH_REG packet: header + [offset, v0,v1,v2,v3,v4] (5 registers @ 0x100).
        const uint32_t M = 6;                                   // payload dwords (offset + 5 values)
        uint32_t pkt[1 + M];
        pkt[0] = 0xC0000000u | ((M - 1u) << 16) | (0x76u << 8); // type3, len, op=IT_SET_SH_REG
        pkt[1] = 0x100u;                                        // start register offset
        for (uint32_t k = 0; k < 5; k++) pkt[2 + k] = 0xD0000000u + k;
        GpuState s2;
        run_cb(pkt, 1 + M, s2);
        CHECK(s2.sh.size() == 5, "SET_SH_REG range set all 5 registers (not just the first)");
        bool all = true;
        for (uint32_t k = 0; k < 5; k++) all &= (s2.sh.count(0x100u + k) && s2.sh[0x100u + k] == 0xD0000000u + k);
        CHECK(all, "SET_SH_REG range values sh[0x100..0x104] are the consecutive payload values");
    }

    // SetRegsIndirect reads its {offset,value} array from GUEST memory (regs_vaddr from the packet).
    // A freed/decommitted or recycled command buffer (#312) can leave that address unmapped; every
    // other guest read in the command processor is guest_readable-guarded, and this one now is too.
    // An unmapped regs array must be SKIPPED (no host OOB read), not dereferenced -> host SIGSEGV.
    {
        uint32_t cb[64]; memset(cb, 0, sizeof cb);
        Dcb ud{}; ud.bottom = cb; ud.top = cb + 64; ud.cursor_up = cb; ud.cursor_down = cb + 64;
        const uint64_t unmapped = 0x0000deadbeef0000ull;          // not in any host/guest mapping
        setsh((uint64_t)(uintptr_t)&ud, unmapped, 4, 0, 0, 0);    // 4 regs @ an unmapped address
        GpuState su;
        run_cb(cb, 64, su);                                       // must return (guard skips), not SIGSEGV
        CHECK(su.sh.empty(), "SetShRegsIndirect with an unmapped array is skipped (no OOB read, no regs applied)");
    }

    // Hardware IT_LOAD_* packets (a Black Flag submit captured on PS5 hardware, #4822):
    {
        ShaderReg sh_array[] = {
            {prosper::agc::Pm4::SPI_SHADER_USER_DATA_PS_0, 0x12345678u},
            {prosper::agc::Pm4::SPI_SHADER_USER_DATA_PS_0 + 1u, 0x9abcdef0u},
        };
        ShaderReg cx_array[] = {
            {prosper::agc::Pm4::DB_DEPTH_SIZE_XY, 0x01000200u},
        };
        const uint64_t sh_addr = (uint64_t)(uintptr_t)sh_array;
        const uint64_t cx_addr = (uint64_t)(uintptr_t)cx_array;

        uint32_t pkt[] = {
            // IT_LOAD_SH_REG_INDEX: 5 dwords
            0xC0000000u | (3u << 16) | (IT_LOAD_SH_REG_INDEX << 8),
            (uint32_t)sh_addr,
            (uint32_t)(sh_addr >> 32),
            0x80000000u,
            2u,
            // IT_LOAD_CONTEXT_REG_INDEX: 5 dwords
            0xC0000000u | (3u << 16) | (IT_LOAD_CONTEXT_REG_INDEX << 8),
            (uint32_t)cx_addr,
            (uint32_t)(cx_addr >> 32),
            0x80000000u,
            1u,
        };
        GpuState s_load;
        run_cb(pkt, std::size(pkt), s_load);
        CHECK(s_load.sh.count(prosper::agc::Pm4::SPI_SHADER_USER_DATA_PS_0) &&
                  s_load.sh[prosper::agc::Pm4::SPI_SHADER_USER_DATA_PS_0] == 0x12345678u,
              "IT_LOAD_SH_REG_INDEX populates SPI_SHADER_USER_DATA_PS_0");
        CHECK(s_load.sh.count(prosper::agc::Pm4::SPI_SHADER_USER_DATA_PS_0 + 1u) &&
                  s_load.sh[prosper::agc::Pm4::SPI_SHADER_USER_DATA_PS_0 + 1u] == 0x9abcdef0u,
              "IT_LOAD_SH_REG_INDEX populates SPI_SHADER_USER_DATA_PS_0+1");
        CHECK(s_load.cx.count(prosper::agc::Pm4::DB_DEPTH_SIZE_XY) &&
                  s_load.cx[prosper::agc::Pm4::DB_DEPTH_SIZE_XY] == 0x01000200u,
              "IT_LOAD_CONTEXT_REG_INDEX populates DB_DEPTH_SIZE_XY");
    }

    // Hardware IT_RELEASE_MEM packet execution (completion writeback to mapped label):
    {
        // A qword: honor_eop_write() reads the 8-byte label before writing its low 32 bits.
        uint64_t fence_label = 0;
        const uint64_t fence_addr = (uint64_t)(uintptr_t)&fence_label;
        uint32_t rel_pkt[] = {
            // IT_RELEASE_MEM: 8 dwords, data_sel=1 (32-bit), value=0x1234
            0xC0000000u | (6u << 16) | (IT_RELEASE_MEM << 8),
            0x06000528u, (1u << 29) | 0x00010000u,
            (uint32_t)fence_addr, (uint32_t)(fence_addr >> 32),
            0x00001234u, 0x00000000u, 0x00000000u,
        };
        GpuState s_rel;
        run_cb(rel_pkt, std::size(rel_pkt), s_rel);
        CHECK(fence_label == 0x1234u, "IT_RELEASE_MEM writes 32-bit fence value to label");
    }

    // Hardware IT_DISPATCH_DIRECT packet execution:
    {
        uint32_t disp_pkt[] = {
            // IT_DISPATCH_DIRECT: 5 dwords, dims=(64, 16, 1), modifier=0x41
            0xC0000000u | (3u << 16) | (IT_DISPATCH_DIRECT << 8), 64u, 16u, 1u, 0x41u,
        };
        GpuState s_disp;
        run_cb(disp_pkt, std::size(disp_pkt), s_disp);
        CHECK(s_disp.dispatches.size() == 1, "IT_DISPATCH_DIRECT records one dispatch");
        if (!s_disp.dispatches.empty()) {
            CHECK(s_disp.dispatches[0].threads_x == 64u && s_disp.dispatches[0].threads_y == 16u &&
                      s_disp.dispatches[0].threads_z == 1u,
                  "IT_DISPATCH_DIRECT dimensions match");
            CHECK(s_disp.dispatches[0].modifier == 0x41u, "IT_DISPATCH_DIRECT modifier matches");
        }
    }

    // Hardware IT_DRAW_INDEX_AUTO packet execution:
    {
        uint32_t draw_pkt[] = {
            // IT_DRAW_INDEX_AUTO: 3 dwords, count=128, modifier=2
            0xC0000000u | (1u << 16) | (IT_DRAW_INDEX_AUTO << 8),
            128u,
            2u,
        };
        GpuState s_draw;
        run_cb(draw_pkt, std::size(draw_pkt), s_draw);
        CHECK(s_draw.draws.size() == 1, "IT_DRAW_INDEX_AUTO records one draw");
        if (!s_draw.draws.empty()) {
            CHECK(s_draw.draws[0].index_count == 128u, "IT_DRAW_INDEX_AUTO index_count matches");
        }
    }

    // Hardware IT_WRITE_DATA packet execution:
    {
        uint32_t mem_target = 0;
        const uint64_t target_addr = (uint64_t)(uintptr_t)&mem_target;
        uint32_t wd_pkt[] = {
            // IT_WRITE_DATA: 5 dwords, DST_SEL=5 (memory), addr=target_addr, data=0xbeefcafe
            0xC0000000u | (3u << 16) | (IT_WRITE_DATA << 8),
            5u << 8,
            (uint32_t)target_addr,
            (uint32_t)(target_addr >> 32),
            0xbeefcafeu,
        };
        GpuState s_wd;
        run_cb(wd_pkt, std::size(wd_pkt), s_wd);
        CHECK(mem_target == 0xbeefcafeu, "IT_WRITE_DATA writes inline data to target address");
    }

    // WriteData(null data, num>0): the packet declares 5+num dwords and cmd[4]=num tells the CP how many
    // inline dwords to write to the destination. With a null data pointer the builder must zero-fill the
    // tail cmd[5..], never leave STALE ring-buffer memory there (the CP would write that stale content
    // into guest memory — the draw_index_auto stale-tail class). Build into a pre-dirtied buffer and
    // check the emitted packet's data dwords are zero, not the sentinel.
    {
        auto writedata = Hle::lookup("i1jyy49AjXU");   // sceAgcDcbWriteData
        CHECK(writedata != nullptr, "sceAgcDcbWriteData builder registered");
        if (writedata) {
            uint32_t cb[64];
            for (auto& w : cb) w = 0xDEADBEEFu;        // pre-dirty: a stale tail would keep this sentinel
            Dcb wd{}; wd.bottom = cb; wd.top = cb + 64; wd.cursor_up = cb; wd.cursor_down = cb + 64;
            // (buf, dst, cache_policy, addr, data=null, num=4)
            uint64_t pkt = writedata((uint64_t)(uintptr_t)&wd, 0x1000, 0, 0x2000, /*data=*/0, /*num=*/4);
            CHECK(pkt != 0, "WriteData(null data) built a packet");
            const uint32_t* p = (const uint32_t*)(uintptr_t)pkt;   // p[4]=num, p[5..8]=inline data dwords
            CHECK(p && p[4] == 4, "WriteData packet declares num=4 inline dwords");
            CHECK(p && p[5] == 0 && p[6] == 0 && p[7] == 0 && p[8] == 0,
                  "WriteData(null data, num=4) zero-fills the packet tail (no stale ring memory)");
        }
    }

    // In-stream flip (sceAgcDcbSetFlip -> R_FLIP): the game flips via the Dcb, not the sceVideoOut
    // API, so the CommandProcessor MUST perform the videoout flip when it reaches the packet —
    // GetFlipStatus's count/flipArg/currentBuffer are what Unity's frame pacer polls before building
    // the next frame; a dropped in-stream flip stalls the game at one rendered frame.
    {
        auto open       = Hle::lookup(nid_hash("sceVideoOutOpen"));
        auto setflip    = Hle::lookup("YUeqkyT7mEQ");                            // sceAgcDcbSetFlip
        auto flipstatus = Hle::lookup(nid_hash("sceVideoOutGetFlipStatus"));
        CHECK(open && setflip && flipstatus,
              "VideoOutOpen + SetFlip builder + GetFlipStatus registered");
        if (open && setflip && flipstatus) {
            const uint64_t handle = open(0, 0, 0, 0, 0, 0);
            uint8_t st_before[0x40], st_after[0x40];
            flipstatus(handle, (uint64_t)(uintptr_t)st_before, 0, 0, 0, 0);
            uint32_t fbuf[64]; memset(fbuf, 0, sizeof fbuf);
            Dcb fd{}; fd.bottom = fbuf; fd.top = fbuf + 64; fd.cursor_up = fbuf; fd.cursor_down = fbuf + 64;
            setflip((uint64_t)(uintptr_t)&fd, handle, 1, 2, 0x1234567890abcdefull, 0);
            GpuState s3;
            run_cb(fbuf, 64, s3);
            flipstatus(handle, (uint64_t)(uintptr_t)st_after, 0, 0, 0, 0);
            uint64_t cnt_b = *(uint64_t*)(st_before + 0x00), cnt_a = *(uint64_t*)(st_after + 0x00);
            int64_t  arg_a = *(int64_t*)(st_after + 0x18);
            int32_t  buf_a = *(int32_t*)(st_after + 0x38);
            CHECK(cnt_a == cnt_b + 1, "in-stream Flip advances GetFlipStatus.count");
            CHECK(arg_a == (int64_t)0x1234567890abcdefll, "in-stream Flip publishes its 64-bit flipArg");
            CHECK(buf_a == 1, "in-stream Flip publishes its buffer index");
        }
    }

    // Indexed draw (sceAgcDcbDrawIndex -> R_DRAW_INDEX, issue #63): the packet must land in
    // GpuState::draws carrying its index data — previously it decoded as an unknown NOP and every
    // indexed draw the guest submitted was silently dropped while the HLE returned success.
    {
        auto drawi = Hle::lookup("q88lQ+GP5Yk");                                 // sceAgcDcbDrawIndex
        CHECK(drawi != nullptr, "DrawIndex builder registered");
        if (drawi) {
            static uint16_t indices[6] = { 0, 1, 2, 0, 2, 3 };
            uint32_t ibuf[64]; memset(ibuf, 0, sizeof ibuf);
            Dcb id{}; id.bottom = ibuf; id.top = ibuf + 64; id.cursor_up = ibuf; id.cursor_down = ibuf + 64;
            auto ID = (uint64_t)(uintptr_t)&id;
            idx(ID, /*index_size*/ 2, 0, 0, 0, 0);              // 16-bit indices
            drawi(ID, /*index_count*/ 6, (uint64_t)(uintptr_t)indices, /*modifier*/ 0x40000000ull, 0, 0);
            GpuState s5;
            run_cb(ibuf, 64, s5);
            CHECK(s5.draws.size() == 1, "DrawIndex recorded one draw");
            if (s5.draws.size() == 1) {
                const auto& d = s5.draws[0];
                CHECK(d.indexed, "draw is marked indexed (fully-decoded packet)");
                CHECK(d.index_count == 6, "indexed draw index_count = 6");
                CHECK(d.index_addr == (uint64_t)(uintptr_t)indices, "index-buffer address carried through");
                CHECK(d.modifier == 0x40000000ull, "draw modifier carried through");
                CHECK(d.state && d.state->index_type == 2, "snapshot carries the index element size (SetIndexType)");
            }
        }
    }

    // #3009: "the guest announced 16-bit" and "the guest never announced anything" are BOTH
    // index_type == 0, and before index_type_announced they were the same state. Downstream they
    // are not: the #304 element-size detectors exist to recover a size the guest never announced,
    // and running them against a title that DID announce lets a byte heuristic overrule a fact.
    //
    // Every arm here folds a REAL stream through the real sceAgcDcb builders, so what is asserted is
    // what the command processor actually derives from guest bytes -- not a hand-set field.
    if (auto drawi = Hle::lookup("q88lQ+GP5Yk")) {
        static uint16_t indices[6] = { 0, 1, 2, 0, 2, 3 };
        auto fold = [&](bool announce, uint32_t size, GpuState& out) {
            uint32_t ibuf[64]; memset(ibuf, 0, sizeof ibuf);
            Dcb id{}; id.bottom = ibuf; id.top = ibuf + 64; id.cursor_up = ibuf; id.cursor_down = ibuf + 64;
            auto ID = (uint64_t)(uintptr_t)&id;
            if (announce) idx(ID, size, 0, 0, 0, 0);
            drawi(ID, 6, (uint64_t)(uintptr_t)indices, 0, 0, 0);
            run_cb(ibuf, 64, out);
        };

        // (a) Never announced -- DOLL / Tomb Raider. index_type is the reset default.
        GpuState quiet;
        fold(/*announce*/false, 0, quiet);
        CHECK(quiet.index_type == 0 && !quiet.index_type_announced,
              "#3009: a stream with no SetIndexSize leaves index_type 0 and announced FALSE");
        CHECK(quiet.draws.size() == 1 && quiet.draws[0].state &&
              !quiet.draws[0].state->index_type_announced,
              "#3009: the per-draw snapshot carries 'never announced' to the executor");

        // (b) Announced 16-bit. IDENTICAL index_type to (a) -- this is the arm the sentinel could
        // not express, and the ONLY thing that separates the two states.
        GpuState announced16;
        fold(/*announce*/true, 0, announced16);
        CHECK(announced16.index_type == 0 && announced16.index_type_announced,
              "#3009: sceAgcDcbSetIndexSize(0) leaves index_type 0 but announced TRUE");
        CHECK(announced16.draws.size() == 1 && announced16.draws[0].state &&
              announced16.draws[0].state->index_type_announced,
              "#3009: the per-draw snapshot carries the announcement (not just its value)");
        CHECK(quiet.index_type == announced16.index_type &&
              quiet.index_type_announced != announced16.index_type_announced,
              "#3009: the two states agree on index_type and DISAGREE on announced -- the whole point");

        // (c) Announced 32-bit: the value still folds, and the flag is not a value.
        GpuState announced32;
        fold(/*announce*/true, 1, announced32);
        CHECK(announced32.index_type == 1 && announced32.index_type_announced,
              "#3009: an announced 32-bit size folds its value AND sets announced");

        // (d) Sticky across a later re-announcement back to 16-bit, on ONE process-lifetime state
        // (agc_graphics_state() is a static, so this is the shape the live fold has). "Ever
        // announced" is the question a draw in a later submit needs answered, and a 32->16 sequence
        // is precisely the state a non-zero sentinel on index_type could not have represented.
        {
            GpuState seq;
            uint32_t b1[64]; memset(b1, 0, sizeof b1);
            Dcb d1{}; d1.bottom = b1; d1.top = b1 + 64; d1.cursor_up = b1; d1.cursor_down = b1 + 64;
            idx((uint64_t)(uintptr_t)&d1, 1, 0, 0, 0, 0);
            run_cb(b1, 64, seq);
            uint32_t b2[64]; memset(b2, 0, sizeof b2);
            Dcb d2{}; d2.bottom = b2; d2.top = b2 + 64; d2.cursor_up = b2; d2.cursor_down = b2 + 64;
            idx((uint64_t)(uintptr_t)&d2, 0, 0, 0, 0, 0);
            run_cb(b2, 64, seq);
            CHECK(seq.index_type == 0 && seq.index_type_announced,
                  "#3009: announcing 32-bit then 16-bit ends at index_type 0 with announced still TRUE");
        }
    }

    // Per-draw register snapshots: each DrawIndexAuto captures the register state AT the draw, so a
    // register changed between two draws is visible in the first draw's snapshot at its old value.
    // (Consecutive draws with no writes in between share one snapshot.)
    {
        uint32_t pkt[3];
        auto set_sh = [&](uint32_t off, uint32_t val, GpuState& s) {
            pkt[0] = 0xC0000000u | (1u << 16) | (0x76u << 8);   // SET_SH_REG, 2 payload dwords
            pkt[1] = off; pkt[2] = val;
            run_cb(pkt, 3, s);
        };
        uint32_t draw_pkt[3] = { 0xC0000000u | (1u << 16) | (0x10u << 8) | (0x04u << 2), 6, 0 };
        GpuState s4;
        set_sh(0x42, 0xAAAA, s4);
        run_cb(draw_pkt, 3, s4);                    // draw 0 under 0xAAAA
        run_cb(draw_pkt, 3, s4);                    // draw 1: no writes since draw 0
        set_sh(0x42, 0xBBBB, s4);
        run_cb(draw_pkt, 3, s4);                    // draw 2 under 0xBBBB
        CHECK(s4.draws.size() == 3 && s4.draws[0].state && s4.draws[2].state, "3 draws with snapshots");
        if (s4.draws.size() == 3 && s4.draws[0].state && s4.draws[2].state) {
            CHECK(s4.draws[0].state->sh.at(0x42) == 0xAAAA, "draw 0 snapshot holds the value AT the draw");
            CHECK(s4.draws[0].state == s4.draws[1].state, "no-write consecutive draws share one snapshot");
            CHECK(s4.draws[2].state->sh.at(0x42) == 0xBBBB, "draw 2 snapshot holds the updated value");
            CHECK(s4.sh.at(0x42) == 0xBBBB, "folded end state is the last write");
            CHECK(&s4.state_at_draw(0) == s4.draws[0].state.get(), "state_at_draw returns the snapshot");
        }
    }

    // Indirect work retains argument addresses instead of reading them during command folding. The
    // executor consumes them later, after any preceding compute producer has completed.
    {
        auto set_index_buffer = Hle::lookup("l4fM9K-Lyks");
        auto set_indirect_base = Hle::lookup("RmaJwLtc8rY");
        auto stall_parser = Hle::lookup("u2T2DiA5hRI");
        auto draw_indirect = Hle::lookup("t1vNu082-jM");
        auto dispatch_indirect = Hle::lookup("CtB+A9-VxO0");
        CHECK(set_index_buffer && set_indirect_base && stall_parser && draw_indirect &&
              dispatch_indirect, "indirect AGC builders registered");
        if (set_index_buffer && set_indirect_base && stall_parser && draw_indirect &&
            dispatch_indirect) {
            alignas(4) uint32_t graphics_args[8] = {};
            alignas(4) uint32_t compute_args[8] = {};
            alignas(4) uint16_t indices[16] = {};
            uint32_t indirect_buffer[64] = {};
            Dcb indirect_dcb{};
            indirect_dcb.bottom = indirect_buffer;
            indirect_dcb.top = indirect_buffer + 64;
            indirect_dcb.cursor_up = indirect_buffer;
            indirect_dcb.cursor_down = indirect_buffer + 64;
            const uint64_t ID = reinterpret_cast<uint64_t>(&indirect_dcb);
            idx(ID, /*16-bit*/ 0, 0, 0, 0, 0);
            set_index_buffer(ID, reinterpret_cast<uint64_t>(indices), 0, 0, 0, 0);
            set_indirect_base(ID, /*graphics*/ 0,
                              reinterpret_cast<uint64_t>(graphics_args), 0, 0, 0);
            stall_parser(ID, 0, 0, 0, 0, 0);
            draw_indirect(ID, /*byte offset*/ 4, 0x80000000ull, 0, 0, 0);
            set_indirect_base(ID, /*compute*/ 1,
                              reinterpret_cast<uint64_t>(compute_args), 0, 0, 0);
            dispatch_indirect(ID, /*byte offset*/ 8, 1, 0, 0, 0);
            set_indirect_base(ID, /*compute low-only aperture update*/ 1,
                              reinterpret_cast<uint64_t>(compute_args) & UINT32_MAX, 0, 0, 0);
            dispatch_indirect(ID, /*byte offset*/ 12, 1, 0, 0, 0);
            GpuState indirect_state;
            run_cb(indirect_buffer, 64, indirect_state);
            CHECK(indirect_state.indirect_graphics_base == reinterpret_cast<uint64_t>(graphics_args) &&
                  indirect_state.indirect_compute_base == reinterpret_cast<uint64_t>(compute_args),
                  "graphics and compute indirect bases retain independently");
            CHECK(indirect_state.draws.size() == 1 && indirect_state.draws[0].indirect &&
                  indirect_state.draws[0].indexed &&
                  indirect_state.draws[0].index_count == 0 &&
                  indirect_state.draws[0].index_base == reinterpret_cast<uint64_t>(indices) &&
                  indirect_state.draws[0].indirect_args_addr ==
                      reinterpret_cast<uint64_t>(graphics_args) + 4 &&
                  indirect_state.draws[0].modifier == 0x80000000ull,
                  "indexed indirect draw retains base+offset, index binding, and modifier");
            CHECK(indirect_state.dispatches.size() == 2 &&
                  indirect_state.dispatches[0].indirect &&
                  indirect_state.dispatches[0].indirect_args_addr ==
                      reinterpret_cast<uint64_t>(compute_args) + 8 &&
                  indirect_state.dispatches[0].modifier == 0x41,
                  "indirect dispatch retains compute base+offset and enables the shader");
            CHECK(indirect_state.dispatches.size() == 2 &&
                  indirect_state.dispatches[1].indirect_args_addr ==
                      reinterpret_cast<uint64_t>(compute_args) + 12,
                  "low-only indirect base update retains the established GPU-VA aperture");
            CHECK(indirect_state.draws.size() == 1 && indirect_state.dispatches.size() == 2 &&
                  indirect_state.draws[0].command_order <
                      indirect_state.dispatches[0].command_order,
                  "indirect operations retain PM4 stream order");
            CHECK(indirect_state.parser_stalls.size() == 1 &&
                  indirect_state.parser_stalls[0].command_order <
                      indirect_state.draws[0].command_order,
                  "parser visibility barrier remains in the ordered submit timeline");
        }
    }

    // #2929: the NON-indexed indirect draw must survive the same fold, and must NOT arrive claiming
    // to be indexed. `indexed` is what selects the argument-buffer layout the executor reads at the
    // far end of `indirect_args_addr` — five dwords plus an index base, or four without one — so a
    // shared arm that hard-coded `indexed = true` would send the executor to read a fifth dword the
    // guest never wrote and then reject the draw for having no index base. An index buffer IS bound
    // here, deliberately: the draw must still refuse to inherit it.
    {
        auto set_index_buffer = Hle::lookup("l4fM9K-Lyks");
        auto set_indirect_base = Hle::lookup("RmaJwLtc8rY");
        auto draw_nonindexed_indirect = Hle::lookup("1q1titRBL6o");
        CHECK(set_index_buffer && set_indirect_base && draw_nonindexed_indirect,
              "#2929: sceAgcDcbDrawIndirect is registered alongside the indirect base builder");
        if (set_index_buffer && set_indirect_base && draw_nonindexed_indirect) {
            alignas(4) uint32_t graphics_args[8] = {};
            alignas(4) uint16_t indices[16] = {};
            uint32_t buf[64] = {};
            Dcb dcb2{};
            dcb2.bottom = buf; dcb2.top = buf + 64;
            dcb2.cursor_up = buf; dcb2.cursor_down = buf + 64;
            const uint64_t D2 = reinterpret_cast<uint64_t>(&dcb2);
            idx(D2, /*16-bit*/ 0, 0, 0, 0, 0);
            set_index_buffer(D2, reinterpret_cast<uint64_t>(indices), 0, 0, 0, 0);
            set_indirect_base(D2, /*graphics*/ 0, reinterpret_cast<uint64_t>(graphics_args), 0, 0, 0);
            draw_nonindexed_indirect(D2, /*byte offset*/ 16, 0x90000000ull, 0, 0, 0);
            GpuState st2;
            run_cb(buf, 64, st2);
            CHECK(st2.draws.size() == 1 && st2.draws[0].indirect &&
                  st2.draws[0].indirect_args_addr ==
                      reinterpret_cast<uint64_t>(graphics_args) + 16 &&
                  st2.draws[0].modifier == 0x90000000ull,
                  "#2929: non-indexed indirect draw retains the graphics base + offset and modifier");
            CHECK(st2.draws.size() == 1 && !st2.draws[0].indexed && st2.draws[0].index_base == 0,
                  "#2929: ... and is NOT indexed, even with an index buffer bound");
        }
    }

    // sceAgcAcbDispatchIndirect carries a WHOLE 64-bit argument address, not a byte offset from a
    // base, because the async-compute ring has no base to offset from: libSceAgc 3.20 exports 36
    // sceAgcAcb* entry points and not one of them sets an indirect-argument base. Sharing the DCB
    // builder for both NIDs truncated the address to 32 bits and then added the DCB's base (zero on
    // that ring), so every async indirect dispatch resolved to an unmapped low address and was
    // skipped for the life of the process — Astro Bot's world map lost its 0x500571000 consumer this
    // way on every boot (#3218).
    //
    // The arm that makes this a behaviour test rather than a decode test is the ADDRESS ITSELF. It
    // is Astro Bot's own argument allocation, used verbatim, precisely BECAUSE its upper half is
    // nonzero: a truncating builder still reproduces the low 32 bits, so an address that fits in 32
    // bits would pass either way. Nothing dereferences it — the command processor retains an
    // indirect argument address and the executor reads it much later — so it needs no mapping, and
    // an ordinary heap allocation would not have served: measured here, the test process's heap
    // lands below 4 GiB (0x345cccd0), which is exactly the case this arm must not be.
    {
        auto acb_dispatch_indirect = Hle::lookup("j3EtxFkSIhQ");
        auto dcb_dispatch_indirect = Hle::lookup("CtB+A9-VxO0");
        auto set_indirect_base = Hle::lookup("RmaJwLtc8rY");
        CHECK(acb_dispatch_indirect && dcb_dispatch_indirect && set_indirect_base,
              "ACB and DCB indirect dispatch builders are registered separately");
        if (acb_dispatch_indirect && dcb_dispatch_indirect && set_indirect_base) {
            const uint64_t args_addr = 0x5074063c0ull;   // Astro Bot's own, upper half 0x5
            CHECK(args_addr > UINT32_MAX,
                  "the argument address has a nonzero upper half, so truncation is observable");
            uint32_t acb_buffer[64] = {};
            Dcb acb{};
            acb.bottom = acb_buffer; acb.top = acb_buffer + 64;
            acb.cursor_up = acb_buffer; acb.cursor_down = acb_buffer + 64;
            const uint64_t AID = reinterpret_cast<uint64_t>(&acb);
            // No SetBase: the ACB has none, and the packet must not need one.
            acb_dispatch_indirect(AID, args_addr, /*modifier*/ 0x22222222ull, 0, 0, 0);
            const size_t acb_dwords = static_cast<size_t>(acb.cursor_up - acb_buffer);
            GpuState acb_state;
            run_cb(acb_buffer, acb_dwords, acb_state);
            if (acb_state.dispatches.size() == 1)
                printf("       acb args_addr=0x%llx want=0x%llx\n",
                       (unsigned long long)acb_state.dispatches[0].indirect_args_addr,
                       (unsigned long long)args_addr);
            CHECK(acb_state.dispatches.size() == 1 && acb_state.dispatches[0].indirect &&
                  acb_state.dispatches[0].indirect_args_addr == args_addr,
                  "ACB indirect dispatch resolves to the whole address with no base");
            CHECK(acb_state.dispatches.size() == 1 && acb_state.dispatches[0].modifier == 0x2061ull,
                  "ACB indirect dispatch writes the initiator a console writes");
            CHECK(acb_state.indirect_compute_base == 0,
                  "an ACB indirect dispatch sets no indirect-argument base");
            // The DCB form is unchanged and still base-relative, so the split cannot have been made
            // by turning every DispatchIndirect into an absolute address.
            uint32_t dcb_buffer[64] = {};
            Dcb dcb{};
            dcb.bottom = dcb_buffer; dcb.top = dcb_buffer + 64;
            dcb.cursor_up = dcb_buffer; dcb.cursor_down = dcb_buffer + 64;
            const uint64_t DID = reinterpret_cast<uint64_t>(&dcb);
            set_indirect_base(DID, /*compute*/ 1, args_addr, 0, 0, 0);
            dcb_dispatch_indirect(DID, /*byte offset*/ 16, /*modifier*/ 1, 0, 0, 0);
            const size_t dcb_dwords = static_cast<size_t>(dcb.cursor_up - dcb_buffer);
            GpuState dcb_state;
            run_cb(dcb_buffer, dcb_dwords, dcb_state);
            CHECK(dcb_state.dispatches.size() == 1 &&
                  dcb_state.dispatches[0].indirect_args_addr == args_addr + 16,
                  "DCB indirect dispatch is still base + byte offset");
        }
    }

    // Compute is not executed yet, but each DispatchDirect must retain its exact register state so
    // producer-provenance diagnostics can resolve the bound shader and resources (#524).
    {
        namespace P = prosper::agc::Pm4;
        uint32_t cbuf[128]; memset(cbuf, 0, sizeof cbuf);
        Dcb cd{}; cd.bottom = cbuf; cd.top = cbuf + 128; cd.cursor_up = cbuf; cd.cursor_down = cbuf + 128;
        auto CD = (uint64_t)(uintptr_t)&cd;
        ShaderReg cregs0[2] = {
            {P::COMPUTE_PGM_LO, 0x00123456u},
            {P::COMPUTE_USER_DATA_0 + 3, 0xAAAA1111u},
        };
        ShaderReg cregs1[1] = {{P::COMPUTE_USER_DATA_0 + 3, 0xBBBB2222u}};
        reset(CD, 0x3ff, 0, 0, 0, 0);
        setsh(CD, (uint64_t)(uintptr_t)cregs0, 2, 0, 0, 0);
        ShaderReg thread_regs[3] = {
            {P::COMPUTE_NUM_THREAD_X, 64}, {P::COMPUTE_NUM_THREAD_Y, 2}, {P::COMPUTE_NUM_THREAD_Z, 1},
        };
        setsh(CD, (uint64_t)(uintptr_t)thread_regs, 3, 0, 0, 0);
        dispatch(CD, 130, 5, 3, 0x21, 0); // USE_THREAD_DIMENSIONS
        setsh(CD, (uint64_t)(uintptr_t)cregs1, 1, 0, 0, 0);
        dispatch(CD, 8, 2, 3, 0, 0); // native workgroup dimensions, no field of the modifier set
        GpuState cs;
        run_cb(cbuf, 128, cs);
        CHECK(cs.dispatch_count == 2 && cs.dispatches.size() == 2,
              "2 compute dispatches counted and retained");
        if (cs.dispatches.size() == 2) {
            CHECK(cs.dispatches[0].threads_x == 130 && cs.dispatches[0].threads_y == 5 &&
                  cs.dispatches[0].threads_z == 3, "dispatch 0 retains raw API dimensions");
            CHECK(cs.dispatches[0].modifier == 0x61 && cs.dispatches[1].modifier == 0x41,
                  "a dispatch keeps the modifier's own fields and always enables the shader");
            auto launch = resolve_compute_launch(cs.dispatches[0]);
            CHECK(launch.local_x == 64 && launch.local_y == 2 && launch.local_z == 1,
                  "dispatch launch resolves local size from retained registers");
            CHECK(launch.groups_x == 3 && launch.groups_y == 3 && launch.groups_z == 3,
                  "dispatch launch ceil-divides non-divisible thread counts");
            CHECK(launch.threads_x == 130 && launch.threads_y == 5 && launch.threads_z == 3,
                  "thread-dimension dispatch retains its requested invocation extent");
            CHECK(cs.dispatches[0].state &&
                  cs.dispatches[0].state->sh.at(P::COMPUTE_USER_DATA_0 + 3) == 0xAAAA1111u,
                  "dispatch 0 snapshot retains pre-update compute user data");
            CHECK(cs.dispatches[1].state &&
                  cs.dispatches[1].state->sh.at(P::COMPUTE_USER_DATA_0 + 3) == 0xBBBB2222u,
                  "dispatch 1 snapshot retains updated compute user data");
            CHECK(cs.dispatches[1].threads_x == 8 && cs.dispatches[1].threads_y == 2 &&
                  cs.dispatches[1].threads_z == 3, "dispatch 1 asymmetric raw dimensions retained");
            launch = resolve_compute_launch(cs.dispatches[1]);
            CHECK(launch.groups_x == 8 && launch.groups_y == 2 && launch.groups_z == 3,
                  "group-dimension dispatch does not divide its dimensions a second time");
            CHECK(launch.threads_x == 512 && launch.threads_y == 4 && launch.threads_z == 3,
                  "group-dimension dispatch reports the full local-size-expanded thread extent");
            CHECK(cs.dispatches[0].command_order > 0 &&
                  cs.dispatches[0].command_order < cs.dispatches[1].command_order,
                  "dispatches retain monotonic PM4 stream order");
        }
    }

    // A raw DMA_DATA census must not be inferred from `dma_copies`: that execution vector contains
    // address-backed copies only. The journal is diagnostic work and must also remain completely
    // dormant in ordinary gameplay. These two arms prove both halves independently: forcing the gate
    // open makes the disabled check fail, while forcing it closed makes the enabled checks fail.
    {
        uint32_t stream[26] = {};
        stream[0] = PM4(6, IT_NOP, R_DISPATCH_DIRECT);
        stream[1] = stream[2] = stream[3] = 1;
        stream[6] = PM4(7, IT_NOP, R_DMA_DATA);
        stream[7] = 0xc70; stream[8] = 0;       // raw GDS offset destination
        stream[9] = 0;     stream[10] = 0;      // immediate zero
        stream[11] = 4;    stream[12] = 1;      // dst selector 1: GDS
        stream[13] = PM4(6, IT_NOP, R_DISPATCH_DIRECT);
        stream[14] = stream[15] = stream[16] = 1;
        stream[19] = PM4(7, IT_NOP, R_DMA_DATA);
        stream[20] = 0x44; stream[21] = 0;      // invalid low memory destination
        stream[22] = 0;    stream[23] = 0;
        stream[24] = 4;    stream[25] = 3;      // ordinary memory selector

        // PROSPER_GPU_TIMELINE is intentionally absent in this executable. Feed the runtime gate to
        // a normal submit state exactly as hle_agc does, then prove decode performs no record work.
#ifdef _WIN32
        _putenv_s("PROSPER_GPU_TIMELINE", "");
#else
        unsetenv("PROSPER_GPU_TIMELINE");
#endif
        GpuState ordinary;
        ordinary.capture_dma_data_records = begin_gpu_timeline_submit(1);
        const size_t ordinary_applied = run_command_buffer(stream, 26, ordinary);
        CHECK(ordinary_applied == 4 && !ordinary.capture_dma_data_records &&
                  ordinary.dma_data_record_count == 0 && ordinary.dma_data_records.empty() &&
                  !ordinary.dma_data_records_truncated,
              "absent PROSPER_GPU_TIMELINE performs zero raw DMA_DATA journal writes");

        GpuState journal;
        journal.capture_dma_data_records = true;
        const size_t applied = run_command_buffer(stream, 26, journal);
        CHECK(applied == 4 && journal.dma_data_record_count == 2 &&
                  journal.dma_data_records.size() == 2 &&
                  !journal.dma_data_records_truncated,
              "enabled raw DMA_DATA journal includes GDS-immediate and rejected packets before execution");
        CHECK(journal.dispatches.size() == 2 && journal.dma_data_records.size() == 2 &&
                  journal.dispatches[0].command_order <
                      journal.dma_data_records[0].command_order &&
                  journal.dma_data_records[0].command_order <
                      journal.dispatches[1].command_order &&
                  journal.dma_data_records[0].dst == 0xc70 &&
                  journal.dma_data_records[0].src == 0 &&
                  journal.dma_data_records[0].bytes == 4 &&
                  journal.dma_data_records[0].sels == 1 &&
                  journal.dma_data_records[0].packet_addr ==
                      reinterpret_cast<uint64_t>(&stream[6]) &&
                  journal.dma_data_records[1].dst == 0x44 &&
                  journal.dma_data_records[1].sels == 3,
              "raw DMA_DATA journal preserves exact PM4 order, operands, selectors, and packet identity");
        prosper_gpu_drain_completion_writes();
    }

    // The decoder also accepts the older three-dimension custom packet used by focused tools. With
    // no trailing modifier it must deterministically use modifier=0 (workgroup dimensions), rather
    // than accidentally treating its dimensions as total threads.
    {
        constexpr uint32_t short_dispatch[] = {
            0xC0000000u | (2u << 16) | (0x10u << 8) | (0x1au << 2),
            11, 7, 3,
        };
        GpuState short_state;
        run_cb(short_dispatch, 5, short_state);
        CHECK(short_state.dispatches.size() == 1 && short_state.dispatches[0].modifier == 0,
              "short dispatch packet defaults its missing modifier to workgroup mode");
        if (short_state.dispatches.size() == 1) {
            const auto launch = resolve_compute_launch(short_state.dispatches[0]);
            CHECK(launch.groups_x == 11 && launch.groups_y == 7 && launch.groups_z == 3,
                  "short dispatch dimensions remain workgroup counts");
        }
    }

    // #911: the workgroup local size is COMPUTE_NUM_THREAD_*.NUM_THREAD_FULL [15:0]; a nonzero
    // NUM_THREAD_PARTIAL in bits [31:16] must NOT be folded into the dimension. Program X with a set
    // PARTIAL field (0x3 << 16) over a real count of 32; the resolved local_x must be 32, not 0x30020.
    {
        namespace P = prosper::agc::Pm4;
        alignas(4) uint32_t cbuf[128];
        Dcb cd{}; cd.bottom = cbuf; cd.top = cbuf + 128; cd.cursor_up = cbuf; cd.cursor_down = cbuf + 128;
        auto CD = (uint64_t)(uintptr_t)&cd;
        reset(CD, 0x3ff, 0, 0, 0, 0);
        ShaderReg thread_regs[3] = {
            {P::COMPUTE_NUM_THREAD_X, (0x3u << 16) | 32u},   // PARTIAL=3, FULL=32
            {P::COMPUTE_NUM_THREAD_Y, (0x7u << 16) | 4u},    // PARTIAL=7, FULL=4
            {P::COMPUTE_NUM_THREAD_Z, 1u},
        };
        setsh(CD, (uint64_t)(uintptr_t)thread_regs, 3, 0, 0, 0);
        dispatch(CD, 32, 4, 1, 0x1, 0);   // native workgroup dimensions
        GpuState cs;
        run_cb(cbuf, 128, cs);
        CHECK(cs.dispatches.size() == 1, "#911 masked-thread dispatch counted");
        if (cs.dispatches.size() == 1) {
            const auto launch = resolve_compute_launch(cs.dispatches[0]);
            CHECK(launch.local_x == 32 && launch.local_y == 4 && launch.local_z == 1,
                  "#911: NUM_THREAD local size masks to FULL [15:0], ignoring PARTIAL [31:16]");
        }
    }

    // PROSPER_REGWATCH selector (#1459). The parse is pure so the register-write watch can be
    // validated without a guest, a GPU, or an environment variable.
    {
        using prosper::gpu::parse_reg_watch;
        using prosper::gpu::RegClass;

        CHECK(parse_reg_watch(nullptr).empty() && parse_reg_watch("").empty(),
              "an absent or empty PROSPER_REGWATCH watches nothing");

        const auto plain = parse_reg_watch("0x202");
        CHECK(plain.size() == 1 && plain[0].offset == 0x202u &&
                  plain[0].reg_class == RegClass::Cx,
              "a bare offset defaults to the Cx context register file");

        const auto list = parse_reg_watch(" 0x202 , 0x8e,0x8f ");
        CHECK(list.size() == 3 && list[0].offset == 0x202u && list[1].offset == 0x8eu &&
                  list[2].offset == 0x8fu,
              "a comma list parses every entry and tolerates surrounding spaces");

        const auto classed = parse_reg_watch("Sh:0x10,Uc:2,cx:0x202");
        CHECK(classed.size() == 3 && classed[0].reg_class == RegClass::Sh &&
                  classed[1].reg_class == RegClass::Uc && classed[1].offset == 2u &&
                  classed[2].reg_class == RegClass::Cx,
              "an explicit class prefix selects the register file and decimal offsets parse");

        // One malformed entry must not silently disable the rest of the watch: a selector that
        // quietly narrows itself would make "no writes observed" mean two different things.
        const auto tolerant = parse_reg_watch("0x202,notahex,Zz:5,,0x8e");
        CHECK(tolerant.size() == 2 && tolerant[0].offset == 0x202u &&
                  tolerant[1].offset == 0x8eu,
              "unparsable and unknown-class entries are skipped without dropping valid ones");

        const auto deduped = parse_reg_watch("0x202,0x202,Cx:0x202");
        CHECK(deduped.size() == 1,
              "a repeated register is watched once so one write reports one line");

        // `Cx:*` censuses a whole class. Without it, "this title never writes register X" cannot be
        // told apart from "X was not on the list I guessed", which is the question the watch exists
        // to answer.
        const auto whole = parse_reg_watch("Sh:*");
        CHECK(whole.size() == 1 && whole[0].all_offsets &&
                  whole[0].reg_class == RegClass::Sh,
              "a class-qualified * watches every offset of that class");

        CHECK(parse_reg_watch("*").empty(),
              "a bare * names no register file and is skipped like any unparsable entry");

        const auto mixed = parse_reg_watch("Cx:*,Cx:0x202");
        CHECK(mixed.size() == 2 && mixed[0].all_offsets && !mixed[1].all_offsets,
              "a whole-class watch and a single offset of the same class are distinct entries");

        const auto both = parse_reg_watch("Cx:*,Cx:*");
        CHECK(both.size() == 1, "a repeated whole-class watch is deduplicated");
    }

    if (fails) { printf("== FAIL: %d ==\n", fails); return 1; }
    printf("== PASS ==\n");
    return 0;
}
