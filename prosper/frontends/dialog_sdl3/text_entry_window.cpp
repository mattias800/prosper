// text_entry_window.cpp -- see text_entry_window.hpp.
#include "text_entry_window.hpp"

#include "text_entry_keys.hpp"

#include <SDL3/SDL.h>
#include <algorithm>
#include <cstdlib>
#include <string>

namespace prosper {
namespace {
constexpr int kEndOk = 0, kEndCancelled = 1;
constexpr float kScale = 2;   // the debug font has 8x8 dots per letter
constexpr float kKey = 28, kGap = 3, kLeft = 12, kTop = 58, kLetter = 8;
constexpr float kWidth = 2 * kLeft + 10 * kKey;
constexpr Sint16 kStickOn = 20000, kStickOff = 9000;

SDL_FRect key_area(const TextEntryKeys& keys, size_t row, size_t column) {
    float left = kLeft;
    for (size_t i = 0; i < column; ++i) left += keys.rows()[row][i].width * kKey;
    return {left, kTop + static_cast<float>(row) * kKey,
            keys.rows()[row][column].width * kKey - kGap, kKey - kGap};
}
float window_height(const TextEntryKeys& keys) {
    return kTop + static_cast<float>(keys.rows().size()) * kKey + 40;
}

void draw(SDL_Renderer* to, const TextEntryKeys& keys, const std::string& title) {
    SDL_SetRenderDrawColor(to, 28, 30, 40, 255);
    SDL_RenderClear(to);
    SDL_SetRenderDrawColor(to, 225, 225, 230, 255);
    SDL_RenderDebugText(to, kLeft, 12, title.empty() ? "Enter text" : title.c_str());
    const SDL_FRect field{kLeft, 26, 10 * kKey - kGap, 22};
    SDL_RenderRect(to, &field);
    // The end of a long text is what is being typed.
    constexpr size_t kFits = 32;
    const std::string shown = keys.text() + "_";
    SDL_RenderDebugText(to, kLeft + 7, 33,
                        shown.c_str() + (shown.size() > kFits ? shown.size() - kFits : 0));
    for (size_t row = 0; row < keys.rows().size(); ++row)
        for (size_t column = 0; column < keys.rows()[row].size(); ++column) {
            const auto& key = keys.rows()[row][column];
            const SDL_FRect area = key_area(keys, row, column);
            const bool selected = row == keys.row() && column == keys.column();
            SDL_SetRenderDrawColor(to, selected ? 70 : 52, selected ? 120 : 56, selected ? 210 : 72,
                                   255);
            SDL_RenderFillRect(to, &area);
            SDL_SetRenderDrawColor(to, 240, 240, 245, 255);
            const std::string label = key.types ? std::string(1, keys.shown(key)) : key.label;
            SDL_RenderDebugText(to,
                                area.x + (area.w - kLetter * static_cast<float>(label.size())) / 2,
                                area.y + (area.h - kLetter) / 2, label.c_str());
        }
    SDL_SetRenderDrawColor(to, 150, 154, 170, 255);
    const float help = window_height(keys) - 30;
    SDL_RenderDebugText(to, kLeft, help, "Cross type  Square delete  L2 shift");
    SDL_RenderDebugText(to, kLeft, help + 13, "Options done  Circle cancel");
    SDL_RenderPresent(to);
}

void on_pad_button(TextEntryKeys& keys, uint8_t button) {
    switch (button) {
        case SDL_GAMEPAD_BUTTON_DPAD_LEFT: keys.move(-1, 0); break;
        case SDL_GAMEPAD_BUTTON_DPAD_RIGHT: keys.move(1, 0); break;
        case SDL_GAMEPAD_BUTTON_DPAD_UP: keys.move(0, -1); break;
        case SDL_GAMEPAD_BUTTON_DPAD_DOWN: keys.move(0, 1); break;
        case SDL_GAMEPAD_BUTTON_SOUTH: keys.press(); break;
        case SDL_GAMEPAD_BUTTON_EAST: keys.cancel(); break;
        case SDL_GAMEPAD_BUTTON_WEST: keys.erase(); break;
        case SDL_GAMEPAD_BUTTON_NORTH: keys.type(" "); break;
        case SDL_GAMEPAD_BUTTON_START: keys.accept(); break;
        default: break;
    }
}

// One step each time the stick or the trigger leaves its rest position.
class Axes {
public:
    void on(TextEntryKeys& keys, const SDL_GamepadAxisEvent& axis) {
        if (axis.axis >= SDL_GAMEPAD_AXIS_COUNT) return;
        bool& out = out_[axis.axis];
        const int value = axis.value;
        if (std::abs(value) < kStickOff) out = false;
        if (out || std::abs(value) < kStickOn) return;
        out = true;
        const int step = value < 0 ? -1 : 1;
        if (axis.axis == SDL_GAMEPAD_AXIS_LEFTX) keys.move(step, 0);
        if (axis.axis == SDL_GAMEPAD_AXIS_LEFTY) keys.move(0, step);
        if (axis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER) keys.shift();
    }

private:
    bool out_[SDL_GAMEPAD_AXIS_COUNT] = {};
};

void on_key(TextEntryKeys& keys, SDL_Keycode key) {
    switch (key) {
        case SDLK_RETURN:
        case SDLK_KP_ENTER: keys.accept(); break;
        case SDLK_ESCAPE: keys.cancel(); break;
        case SDLK_BACKSPACE: keys.erase(); break;
        case SDLK_LEFT: keys.move(-1, 0); break;
        case SDLK_RIGHT: keys.move(1, 0); break;
        case SDLK_UP: keys.move(0, -1); break;
        case SDLK_DOWN: keys.move(0, 1); break;
        default: break;
    }
}

void on_click(TextEntryKeys& keys, float x, float y) {
    const SDL_FPoint at{x / kScale, y / kScale};
    for (size_t row = 0; row < keys.rows().size(); ++row)
        for (size_t column = 0; column < keys.rows()[row].size(); ++column) {
            const SDL_FRect area = key_area(keys, row, column);
            if (!SDL_PointInRectFloat(&at, &area)) continue;
            keys.select(row, column);
            keys.press();
            return;
        }
}

// The app's to handle: it goes back to the queue. Closing the game's window is meant for the app too.
bool quit_was_asked(const SDL_Event& event, SDL_WindowID own) {
    if (event.type != SDL_EVENT_QUIT &&
        (event.type != SDL_EVENT_WINDOW_CLOSE_REQUESTED || event.window.windowID == own))
        return false;
    SDL_Event quit{};
    quit.type = SDL_EVENT_QUIT;
    SDL_PushEvent(&quit);
    return true;
}

// The button that ended the entry is still down, and the game would take it for its own.
void wait_for_release(int button, SDL_WindowID own) {
    const Uint64 until = SDL_GetTicks() + 1000;
    SDL_Event event;
    while (SDL_GetTicks() < until) {
        if (!SDL_WaitEventTimeout(&event, 20)) continue;
        if (event.type == SDL_EVENT_GAMEPAD_BUTTON_UP && event.gbutton.button == button) return;
        if (quit_was_asked(event, own)) return;
    }
}
}   // namespace

int run_text_entry_window(const ImeRequest& request) {
    TextEntryKeys keys(request.initial, request.max_text_length, request.digits);
    SDL_Window* window = nullptr;
    SDL_Renderer* renderer = nullptr;
    const char* title = request.title.empty() ? "prosper - text entry" : request.title.c_str();
    if (!SDL_CreateWindowAndRenderer(title, static_cast<int>(kWidth * kScale),
                                     static_cast<int>(window_height(keys) * kScale),
                                     SDL_WINDOW_ALWAYS_ON_TOP, &window, &renderer)) {
        SDL_Log("prosper: text entry window failed: %s", SDL_GetError());
        return kEndCancelled;
    }
    SDL_SetRenderScale(renderer, kScale, kScale);
    SDL_RaiseWindow(window);
    SDL_StartTextInput(window);
    const SDL_WindowID own = SDL_GetWindowID(window);
    Axes axes;
    int pad_button = -1;
    while (keys.result() == TextEntryKeys::Result::Editing) {
        SDL_Event event;
        while (keys.result() == TextEntryKeys::Result::Editing && SDL_PollEvent(&event)) {
            switch (event.type) {
                case SDL_EVENT_QUIT:
                case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                    quit_was_asked(event, own);
                    keys.cancel();
                    break;
                case SDL_EVENT_TEXT_INPUT: keys.type(event.text.text); break;
                case SDL_EVENT_KEY_DOWN: on_key(keys, event.key.key); break;
                case SDL_EVENT_MOUSE_BUTTON_DOWN:
                    if (event.button.windowID == own)
                        on_click(keys, event.button.x, event.button.y);
                    break;
                case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
                    pad_button = event.gbutton.button;
                    on_pad_button(keys, event.gbutton.button);
                    break;
                case SDL_EVENT_GAMEPAD_BUTTON_UP: pad_button = -1; break;
                case SDL_EVENT_GAMEPAD_AXIS_MOTION: axes.on(keys, event.gaxis); break;
                default: break;
            }
        }
        draw(renderer, keys, request.title);
        SDL_Delay(8);
    }
    if (pad_button >= 0) wait_for_release(pad_button, own);
    SDL_StopTextInput(window);
    SDL_DestroyRenderer(renderer);
    SDL_DestroyWindow(window);
    if (keys.result() != TextEntryKeys::Result::Accepted) return kEndCancelled;
    write_ime_text(request.input_buffer, request.max_text_length, keys.text());
    return kEndOk;
}

}   // namespace prosper
