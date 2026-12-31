// IME keyboard input seam (issue #1093). A frontend (or a headless route) pushes keyboard keys,
// identified by USB HID usage id, into a queue that sceImeUpdate drains — invoking the guest's
// registered event handler per event. Mirrors pad.hpp's pad_set_backend seam for libScePad.
//
// Titles that read input through sceImeKeyboardOpen + sceImeUpdate (e.g. PPSA02664) never touch
// libScePad, so their keyboard input must arrive on this path. Common HID usage ids:
//   Enter=0x28  Space=0x2c  Escape=0x29  A..Z=0x04..0x1d  Right=0x4f Left=0x50 Down=0x51 Up=0x52
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace prosper {
struct ImeScriptWindow {
    uint64_t first = 0, last = 0;
    uint16_t hid = 0;
};

// Pure route parser shared with regression tests. Frame spellings are unsigned decimal/0x counts;
// ranges are inclusive. Returns false and describes the first malformed entry in `error`.
bool parse_ime_script_route(const std::string& text, std::vector<ImeScriptWindow>& out,
                            std::string* error = nullptr);

// Push one keyboard key transition (USB HID usage id) into the IME event queue. Thread-safe;
// drained on the next sceImeUpdate on the guest thread. `down` = key press, else release.
// A press is dropped once the title has opened a controller: the frontend has the same key drive that
// controller, and a title that sees both answers to a keyboard the player does not have (The Forgotten
// City changes its button prompts to keyboard and mouse).
void ime_push_key(uint16_t hid_usage, bool down);

// The title has opened a controller (libScePad).
void ime_note_controller_opened();

// The on-screen keyboard is up. The controller is its own until it closes, as on the console.
bool ime_dialog_is_open();

// PROSPER_HOST_KEYBOARD: the title gets the host's keyboard as a keyboard, whatever else it opens.
bool host_keyboard_offered();
}
