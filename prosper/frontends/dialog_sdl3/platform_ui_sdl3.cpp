// platform_ui_sdl3.cpp — the SDL3 PlatformUi (see dialog_sdl3.hpp). Shows real SDL_ShowMessageBox
// dialogs for the guest MsgDialog / ErrorDialog; the layout parsing is in dialog_helpers.cpp (pure,
// unit-tested). Built only under -DPROSPER_APP=ON. The guest drives dialogs by polling GetStatus until
// it leaves RUNNING, so Open shows the modal (blocking the guest's dialog thread — intended for a
// modal), records the result, and reports FINISHED; the next poll returns it.
#include "dialog_sdl3.hpp"
#include "diagnostics/env_cache.hpp"
#include "dialog_helpers.hpp"
#include "hle/dispatch/dispatch.hpp"
#include "hle/service/platform_ui.hpp"
#include <SDL3/SDL.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace prosper {
namespace {

// Show a modal message box. Returns the clicked button's id (which we set to the guest ButtonId), or
// -1 if it was dismissed without a button (window closed) or SDL failed.
int show_box(uint32_t sdl_flags, const char* title, const char* msg, const MsgButtons& b) {
    SDL_MessageBoxButtonData btns[3] = {};
    for (int i = 0; i < b.count; i++) { btns[i].buttonID = (int)b.id[i]; btns[i].text = b.label[i]; }
    if (b.count > 0) {
        btns[0].flags            |= SDL_MESSAGEBOX_BUTTON_RETURNKEY_DEFAULT;   // first = default (Enter)
        btns[b.count - 1].flags  |= SDL_MESSAGEBOX_BUTTON_ESCAPEKEY_DEFAULT;   // last  = cancel (Esc)
    }
    SDL_MessageBoxData d = {};
    d.flags = sdl_flags; d.title = title; d.message = msg ? msg : ""; d.numbuttons = b.count; d.buttons = btns;
    int clicked = -1;
    if (!SDL_ShowMessageBox(&d, &clicked)) { SDL_Log("prosper: SDL_ShowMessageBox failed: %s", SDL_GetError()); return -1; }
    return clicked;
}

// Run a modal text-entry window (MAIN thread only). Returns endStatus (0=OK, 1=CANCELED) and, on OK,
// writes the entered text (UTF-16) into the request's guest input buffer (bounded by max_text_length).
int run_ime_modal(const ImeRequest& req) {
    // A scripted run has nobody to type: PROSPER_IME_DIALOG_TEXT is the answer to every dialog.
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read once; nothing changes the environment.
    if (const char* scripted = PROSPER_ENV_VALUE("PROSPER_IME_DIALOG_TEXT")) {
        write_ime_text(req.input_buffer, req.max_text_length, scripted);
        return 0;
    }
    SDL_Window* win = nullptr; SDL_Renderer* ren = nullptr;
    const char* wtitle = req.title.empty() ? "prosper - text entry" : req.title.c_str();
    if (!SDL_CreateWindowAndRenderer(wtitle, 560, 150, 0, &win, &ren)) {
        SDL_Log("prosper: ime window failed: %s", SDL_GetError());
        return 1;   // treat as cancel
    }
    SDL_StartTextInput(win);
    std::string text = req.initial;
    int endstatus = 1 /*USER_CANCELED*/;
    bool done = false;
    while (!done) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_EVENT_QUIT) { endstatus = 1; done = true; }
            else if (ev.type == SDL_EVENT_TEXT_INPUT) { text += ev.text.text; }   // UTF-8; write bounds it
            else if (ev.type == SDL_EVENT_KEY_DOWN) {
                SDL_Keycode k = ev.key.key;
                if (k == SDLK_RETURN || k == SDLK_KP_ENTER) { endstatus = 0 /*OK*/; done = true; }
                else if (k == SDLK_ESCAPE) { endstatus = 1; done = true; }
                else if (k == SDLK_BACKSPACE && !text.empty()) {           // pop one UTF-8 code point
                    size_t n = text.size();
                    do { n--; } while (n > 0 && ((unsigned char)text[n] & 0xC0) == 0x80);
                    text.resize(n);
                }
            }
        }
        SDL_SetRenderDrawColor(ren, 28, 30, 40, 255); SDL_RenderClear(ren);
        SDL_SetRenderDrawColor(ren, 225, 225, 230, 255);
        SDL_RenderDebugText(ren, 12, 16, req.title.empty() ? "Enter text:" : req.title.c_str());
        std::string shown = text + "_";
        SDL_RenderDebugText(ren, 12, 52, shown.c_str());
        SDL_RenderDebugText(ren, 12, 118, "Enter = OK     Esc = Cancel");
        SDL_RenderPresent(ren);
        SDL_Delay(8);
    }
    SDL_StopTextInput(win);
    SDL_DestroyRenderer(ren); SDL_DestroyWindow(win);
    if (endstatus == 0) write_ime_text(req.input_buffer, req.max_text_length, text);
    return endstatus;
}

// Unlike SDL_ShowMessageBox, this SaveData modal can be invalidated while it is visible. The guest
// is allowed to Close or re-Open from its polling thread; `active` notices the generation change and
// destroys the stale window before pump() presents a replacement. Returns -2 when invalidated.
template<typename Active>
int run_savedata_modal(const SaveDataRequest& req, Active&& active) {
    if (!active()) return -2;
    SDL_Window* win = nullptr;
    SDL_Renderer* ren = nullptr;
    if (!SDL_CreateWindowAndRenderer("prosper - Saved Data", 560, 220, 0, &win, &ren)) {
        SDL_Log("prosper: saved-data window failed: %s", SDL_GetError());
        return -1;
    }
    const SDL_WindowID window_id = SDL_GetWindowID(win);
    constexpr float button_w = 120.0f, button_h = 36.0f, gap = 12.0f;
    const float total_w = req.buttons.count * button_w + (req.buttons.count - 1) * gap;
    const float first_x = (560.0f - total_w) * 0.5f;
    int clicked = -1;
    bool done = false;
    while (!done && active()) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_EVENT_QUIT) {
                SDL_PushEvent(&ev);
                done = true;
                break;
            } else if (ev.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED &&
                       ev.window.windowID != window_id) {
                // The app window is no longer SDL's last window while this modal exists. Preserve
                // its close request as an app quit instead of draining it inside the modal loop.
                SDL_Event quit{};
                quit.type = SDL_EVENT_QUIT;
                SDL_PushEvent(&quit);
                done = true;
                break;
            } else if (ev.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED &&
                       ev.window.windowID == window_id && req.cancelable) {
                done = true;
            } else if (ev.type == SDL_EVENT_KEY_DOWN && ev.key.windowID == window_id) {
                if (ev.key.key == SDLK_RETURN || ev.key.key == SDLK_KP_ENTER) {
                    clicked = (int)req.buttons.id[0];
                    done = true;
                } else if (ev.key.key == SDLK_ESCAPE && req.cancelable) {
                    clicked = req.buttons.count > 1 ? (int)req.buttons.id[req.buttons.count - 1] : -1;
                    done = true;
                }
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
                       ev.button.windowID == window_id) {
                for (int i = 0; i < req.buttons.count; ++i) {
                    SDL_FRect button{first_x + i * (button_w + gap), 164.0f, button_w, button_h};
                    if (ev.button.x >= button.x && ev.button.x <= button.x + button.w &&
                        ev.button.y >= button.y && ev.button.y <= button.y + button.h) {
                        clicked = (int)req.buttons.id[i];
                        done = true;
                        break;
                    }
                }
            }
        }

        SDL_SetRenderDrawColor(ren, req.error ? 52 : 28, 30, 40, 255);
        SDL_RenderClear(ren);
        SDL_SetRenderDrawColor(ren, 235, 235, 240, 255);
        float text_y = 28.0f;
        size_t line_start = 0;
        do {
            const size_t line_end = req.message.find('\n', line_start);
            const std::string line = req.message.substr(
                line_start, line_end == std::string::npos ? std::string::npos : line_end - line_start);
            SDL_RenderDebugText(ren, 24.0f, text_y, line.c_str());
            text_y += 18.0f;
            if (line_end == std::string::npos) break;
            line_start = line_end + 1;
        } while (line_start <= req.message.size());

        for (int i = 0; i < req.buttons.count; ++i) {
            SDL_FRect button{first_x + i * (button_w + gap), 164.0f, button_w, button_h};
            SDL_SetRenderDrawColor(ren, 66, 72, 92, 255);
            SDL_RenderFillRect(ren, &button);
            SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
            SDL_RenderRect(ren, &button);
            const char* label = req.buttons.label[i] ? req.buttons.label[i] : "";
            const float label_x = button.x + (button.w - 8.0f * std::strlen(label)) * 0.5f;
            SDL_RenderDebugText(ren, label_x, button.y + 14.0f, label);
        }
        SDL_RenderPresent(ren);
        SDL_Delay(8);
    }
    const bool still_active = active();
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    return still_active ? clicked : -2;
}

// Dedicated virtual-slot LIST modal. It renders only guest-provided directory identifiers and an
// optional SAVE new-item label; no host filesystem path or picker crosses the frontend boundary.
// Returns the selected slot index, -1 for cancel, or -2 when a guest Close/re-Open invalidates it.
template<typename Active>
int run_savedata_list(const SaveDataRequest& req, Active&& active) {
    if (!active()) return -2;
    SDL_Window* win = nullptr;
    SDL_Renderer* ren = nullptr;
    if (!SDL_CreateWindowAndRenderer("prosper - Saved Data", 640, 400, 0, &win, &ren)) {
        SDL_Log("prosper: saved-data list window failed: %s", SDL_GetError());
        return -1;
    }
    const SDL_WindowID window_id = SDL_GetWindowID(win);
    constexpr size_t visible_rows = 8;
    constexpr float row_x = 28.0f, row_y = 68.0f, row_w = 584.0f, row_h = 34.0f;
    size_t selected = req.slots.empty() ? 0 : std::min(req.initialSlot, req.slots.size() - 1);
    size_t first = selected >= visible_rows ? selected - visible_rows + 1 : 0;
    int result = -1;
    bool done = false;
    auto reveal = [&] {
        if (selected < first) first = selected;
        if (selected >= first + visible_rows) first = selected - visible_rows + 1;
    };

    while (!done && active()) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            if (ev.type == SDL_EVENT_QUIT) {
                SDL_PushEvent(&ev);
                done = true;
                break;
            } else if (ev.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED &&
                       ev.window.windowID != window_id) {
                SDL_Event quit{};
                quit.type = SDL_EVENT_QUIT;
                SDL_PushEvent(&quit);
                done = true;
                break;
            } else if (ev.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED &&
                       ev.window.windowID == window_id && req.cancelable) {
                done = true;
            } else if (ev.type == SDL_EVENT_KEY_DOWN && ev.key.windowID == window_id) {
                if ((ev.key.key == SDLK_UP || ev.key.key == SDLK_KP_8) && selected > 0) {
                    --selected;
                    reveal();
                } else if ((ev.key.key == SDLK_DOWN || ev.key.key == SDLK_KP_2) &&
                           selected + 1 < req.slots.size()) {
                    ++selected;
                    reveal();
                } else if (ev.key.key == SDLK_HOME && !req.slots.empty()) {
                    selected = 0;
                    reveal();
                } else if (ev.key.key == SDLK_END && !req.slots.empty()) {
                    selected = req.slots.size() - 1;
                    reveal();
                } else if ((ev.key.key == SDLK_RETURN || ev.key.key == SDLK_KP_ENTER) &&
                           !req.slots.empty()) {
                    result = (int)selected;
                    done = true;
                } else if (ev.key.key == SDLK_ESCAPE && req.cancelable) {
                    done = true;
                }
            } else if (ev.type == SDL_EVENT_MOUSE_WHEEL &&
                       ev.wheel.windowID == window_id && !req.slots.empty()) {
                if (ev.wheel.y > 0 && selected > 0) --selected;
                if (ev.wheel.y < 0 && selected + 1 < req.slots.size()) ++selected;
                reveal();
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
                       ev.button.windowID == window_id && ev.button.button == SDL_BUTTON_LEFT) {
                if (ev.button.x >= row_x && ev.button.x <= row_x + row_w &&
                    ev.button.y >= row_y) {
                    const size_t row = (size_t)((ev.button.y - row_y) / row_h);
                    const size_t index = first + row;
                    if (row < visible_rows && index < req.slots.size()) {
                        selected = index;
                        result = (int)selected;
                        done = true;
                    }
                }
            }
        }

        SDL_SetRenderDrawColor(ren, 28, 30, 40, 255);
        SDL_RenderClear(ren);
        SDL_SetRenderDrawColor(ren, 235, 235, 240, 255);
        SDL_RenderDebugText(ren, 28.0f, 24.0f, req.message.c_str());
        if (req.slots.empty()) {
            SDL_RenderDebugText(ren, 28.0f, 84.0f, "There is no saved data.");
        } else {
            const size_t end = std::min(req.slots.size(), first + visible_rows);
            for (size_t index = first; index < end; ++index) {
                const float y = row_y + (float)(index - first) * row_h;
                SDL_FRect row{row_x, y, row_w, row_h - 4.0f};
                if (index == selected) {
                    SDL_SetRenderDrawColor(ren, 76, 132, 214, 255);
                    SDL_RenderFillRect(ren, &row);
                }
                SDL_SetRenderDrawColor(ren, 210, 214, 225, 255);
                SDL_RenderRect(ren, &row);
                const SaveDataSlot& slot = req.slots[index];
                const std::string label = slot.dirName.empty() ?
                    std::string("[New Save] ") + slot.label : slot.label;
                SDL_RenderDebugText(ren, row.x + 12.0f, row.y + 10.0f, label.c_str());
            }
        }
        SDL_SetRenderDrawColor(ren, 220, 220, 230, 255);
        SDL_RenderDebugText(ren, 28.0f, 372.0f,
                            req.cancelable ? "Enter = Select     Esc = Back" : "Enter = Select");
        SDL_RenderPresent(ren);
        SDL_Delay(8);
    }
    const bool still_active = active();
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    return still_active ? result : -2;
}

struct SdlPlatformUi : PlatformUi {
    std::atomic<int>      msg_status{0}, err_status{0};
    std::atomic<uint32_t> msg_btn{1 /*OK*/};

    // MsgDialog. Only user-message mode maps to a message box; progress/system modes fall back to the
    // core's headless handling (return false).
    bool msgDialogOpen(uint64_t param) override {
        MsgRequest r = read_msg_request(param);
        if (r.mode != ORBIS_MSG_DIALOG_MODE_USER_MSG) return false;
        MsgButtons b = msg_buttons_for(r.buttonType);
        if (b.count == 0) return false;
        int clicked = show_box(SDL_MESSAGEBOX_INFORMATION, "prosper", r.msg, b);
        msg_btn.store(clicked >= 0 ? (uint32_t)clicked : b.id[0]);
        msg_status.store(3 /*FINISHED*/);
        return true;
    }
    int  msgDialogStatus() override { return msg_status.load(); }
    int  msgDialogResult(uint64_t result) override { uint32_t id = msg_btn.load(); write_msg_result(result, id); return (int)id; }
    void msgDialogClose() override { msg_status.store(0); }

    // ErrorDialog: a single-OK box reporting the error code.
    bool errorDialogOpen(uint64_t param) override {
        char buf[96];
        std::snprintf(buf, sizeof buf, "An error occurred.\n\nError code: 0x%08X", read_error_code(param));
        show_box(SDL_MESSAGEBOX_ERROR, "prosper - Error", buf, msg_buttons_for(0 /*OK*/));
        err_status.store(3 /*FINISHED*/);
        return true;
    }
    int  errorDialogStatus() override { return err_status.load(); }
    void errorDialogClose() override { err_status.store(0); }

    // SaveDataDialog. Open copies the guest request; the prosper-app main-thread pump owns SDL UI.
    // Modal notices/LIST and the non-modal progress window share the same generation-safe state.
    SaveDataDialogState save_state;
    SDL_Window* save_progress_window = nullptr;
    SDL_Renderer* save_progress_renderer = nullptr;
    uint64_t save_progress_generation = 0;

    bool saveDataDialogOpen(uint64_t param) override {
        SaveDataRequest request = read_savedata_request(param, savedata0_dir_mtime);
        if (!request.supported) return false;
        save_state.open(std::move(request));
        return true;
    }
    int saveDataDialogStatus() override { return save_state.status(); }
    int saveDataDialogResult(uint64_t result) override {
        const SaveDataResultSnapshot snapshot = save_state.result_snapshot();
        write_savedata_result(result, snapshot.request, snapshot.buttonId, snapshot.canceled,
                              snapshot.dirName);
        return (int)snapshot.buttonId;
    }
    void saveDataDialogProgressBarInc(uint32_t target, uint32_t delta) override {
        save_state.progress_inc(target, delta);
    }
    void saveDataDialogProgressBarSetValue(uint32_t target, uint32_t value) override {
        save_state.progress_set(target, value);
    }
    void saveDataDialogClose() override { save_state.close(); }

    void close_progress_window() {
        if (save_progress_renderer) SDL_DestroyRenderer(save_progress_renderer);
        if (save_progress_window) SDL_DestroyWindow(save_progress_window);
        save_progress_renderer = nullptr;
        save_progress_window = nullptr;
        save_progress_generation = 0;
    }

    bool render_progress(const SaveDataProgressSnapshot& progress) {
        if (!progress) {
            close_progress_window();
            return true;
        }
        if (progress.generation != save_progress_generation) {
            close_progress_window();
            const SDL_WindowFlags flags = SDL_WINDOW_ALWAYS_ON_TOP | SDL_WINDOW_UTILITY |
                                          SDL_WINDOW_NOT_FOCUSABLE;
            if (!SDL_CreateWindowAndRenderer("prosper - Saved Data", 560, 160, flags,
                                             &save_progress_window, &save_progress_renderer)) {
                SDL_Log("prosper: saved-data progress window failed: %s", SDL_GetError());
                return false;
            }
            save_progress_generation = progress.generation;
        }

        const uint32_t percent = std::min(progress.value, 100u);
        SDL_SetRenderDrawColor(save_progress_renderer, 28, 30, 40, 255);
        SDL_RenderClear(save_progress_renderer);
        SDL_SetRenderDrawColor(save_progress_renderer, 235, 235, 240, 255);
        const char* message = progress.request.message.empty() ?
            "Saved data operation in progress..." : progress.request.message.c_str();
        SDL_RenderDebugText(save_progress_renderer, 24.0f, 28.0f, message);

        SDL_FRect outline{40.0f, 86.0f, 480.0f, 28.0f};
        SDL_SetRenderDrawColor(save_progress_renderer, 220, 220, 230, 255);
        SDL_RenderRect(save_progress_renderer, &outline);
        SDL_FRect fill{42.0f, 88.0f, 4.76f * percent, 24.0f};
        SDL_SetRenderDrawColor(save_progress_renderer, 76, 132, 214, 255);
        SDL_RenderFillRect(save_progress_renderer, &fill);
        char percent_text[16] = {};
        std::snprintf(percent_text, sizeof percent_text, "%u%%", percent);
        SDL_SetRenderDrawColor(save_progress_renderer, 245, 245, 250, 255);
        SDL_RenderDebugText(save_progress_renderer, 264.0f, 124.0f, percent_text);
        SDL_RenderPresent(save_progress_renderer);
        return true;
    }

    // Ime keyboard presence: a windowed session runs on a host with a keyboard, so report one (#347).
    // This makes sceImeKeyboardGetResourceId/GetInfo report a connected keyboard, enabling a title's
    // keyboard-input option. (Delivering the raw key events to the guest handler is a further step.)
    int keyboardResourceIds(int32_t /*userId*/, uint32_t* outIds, int max) override {
        if (max >= 1 && outIds) { outIds[0] = 1; return 1; }
        return 0;
    }

    // ImeDialog (text entry). Cross-thread: the guest thread calls Open/Status/Result; the MAIN thread
    // runs the actual SDL window (SDL windowing/events are main-thread only) when prosper-app calls
    // sdl_platform_ui_pump() each frame. Open records the request + RUNNING; pump() shows the modal and
    // sets FINISHED; the guest polls Status and then reads its input buffer (written before FINISHED).
    std::mutex          ime_mx;
    ImeRequest          ime_req{};
    std::atomic<int>    ime_status{0 /*OrbisImeDialogStatus::None*/};
    std::atomic<bool>   ime_pending{false};
    std::atomic<int>    ime_endstatus{1 /*USER_CANCELED until confirmed*/};

    bool imeDialogOpen(uint64_t param, uint64_t /*extended*/) override {
        ImeRequest r = read_ime_request(param);
        if (!r.input_buffer) return false;   // nothing to fill -> let the core headless-handle it
        { std::lock_guard<std::mutex> lk(ime_mx); ime_req = r; }
        ime_endstatus.store(1);
        ime_status.store(1 /*Running*/);
        ime_pending.store(true);
        return true;
    }
    int  imeDialogStatus() override { return ime_status.load(); }
    int  imeDialogResult(uint64_t result) override {
        int es = ime_endstatus.load();
        if (result) { uint32_t v = (uint32_t)es; std::memcpy((void*)(uintptr_t)result, &v, 4); }  // endstatus @0
        return es;
    }
    void imeDialogClose() override { ime_pending.store(false); ime_status.store(0 /*None*/); }

    // MAIN-thread: if a text dialog is pending, run its modal to completion (writes the guest buffer,
    // then flips status to FINISHED so the guest's next poll — and its buffer read — see it).
    void pump() {
        const SaveDataProgressSnapshot progress = save_state.progress_snapshot();
        if (!render_progress(progress) && progress)
            save_state.finish_progress(progress.generation);
        const SaveDataModalTicket ticket = save_state.take_pending();
        if (ticket) {
            auto active = [this, generation = ticket.generation] {
                return save_state.active(generation);
            };
            if (ticket.request.slotList) {
                const int selected = run_savedata_list(ticket.request, active);
                if (selected != -2) save_state.complete_list(ticket.generation, selected);
            } else {
                const int clicked = run_savedata_modal(ticket.request, active);
                if (clicked != -2) save_state.complete(ticket.generation, clicked);
            }
        }
        if (ime_pending.exchange(false)) {
            ImeRequest r; { std::lock_guard<std::mutex> lk(ime_mx); r = ime_req; }
            int es = run_ime_modal(r);
            ime_endstatus.store(es);
            ime_status.store(2 /*Finished*/);
        }
    }

    void shutdown() {
        save_state.close();
        close_progress_window();
    }
};

SdlPlatformUi g_sdl_ui;

} // namespace

bool install_sdl3_platform_ui() {
    set_platform_ui(&g_sdl_ui);
    SDL_Log("prosper: SDL3 dialog backend installed (Msg/Error/SaveData list+progress + Ime text entry)");
    return true;
}
void shutdown_sdl3_platform_ui() {
    set_platform_ui(nullptr);
    g_sdl_ui.shutdown();
}
void sdl_platform_ui_pump() { g_sdl_ui.pump(); }

} // namespace prosper
